# Letta Architecture Analysis - AGENTS.md

## Table of Contents
1. [Memory Management System](#1-memory-management-system)
2. [Agent Execution System](#2-agent-execution-system)
3. [Persistence & Context Window Management](#3-persistence--context-window-management)
4. [Key Design Patterns](#4-key-design-patterns)

---

## 1. Memory Management System

### 1.1 Memory Architecture Overview

Letta implements a **layered memory architecture** with three distinct memory types:

| Memory Type | Purpose | Storage | Access Pattern |
|-------------|---------|---------|---------------|
| **Core Memory** | In-context working memory | PostgreSQL (Block table) | Direct read/write via tools |
| **Recall Memory** | Conversation history | PostgreSQL (Message table) | Vector search + in-context loading |
| **Archival Memory** | Long-term storage | Vector database (Passage table) | Semantic search |

### 1.2 Block Schema Design

Memory is organized into **Blocks** - named, typed storage units.

**Database Model** (`letta/orm/block.py:20`):
```python
class Block(OrganizationMixin, SqlalchemyBase, ProjectMixin, TemplateEntityMixin, TemplateMixin):
    __tablename__ = "block"

    label: Mapped[str]           # e.g., "human", "persona", "system/human"
    value: Mapped[str]           # Text content
    limit: Mapped[BigInteger]    # Character limit (default: CORE_MEMORY_BLOCK_CHAR_LIMIT)
    description: Mapped[Optional[str]]  # Human-readable description
    read_only: Mapped[bool]      # Agent permission flag
    hidden: Mapped[Optional[bool]]

    # Optimistic locking for concurrent updates
    version: Mapped[int]         # Incremented on each update
    current_history_entry_id: Mapped[Optional[str]]  # BlockHistory FK

    # Relationships
    agents: Mapped[List["Agent"]]  # Many-to-many via blocks_agents
```

**Pydantic Schema** (`letta/schemas/block.py:67`):
```python
class Block(BaseBlock):
    id: str                      # Auto-generated with BLOCK prefix
    created_by_id: Optional[str]
    last_updated_by_id: Optional[str]
    tags: Optional[List[str]]     # Tag-based organization
```

### 1.3 Memory Class Hierarchy

```
Memory (Base)
├── BasicBlockMemory
│   └── ChatMemory (default: persona + human blocks)
└── (Git-enabled variants with structured labels)
```

**Core Memory Class** (`letta/schemas/memory.py:68`):
```python
class Memory(BaseModel, validate_assignment=True):
    agent_type: Optional[Union["AgentType", str]]
    git_enabled: bool = False
    blocks: List[Block]                    # Core memory blocks
    file_blocks: List[FileBlock] = []     # File content blocks

    def compile(self, tool_usage_rules, sources, max_files_open, llm_config, client_skills) -> str:
        """Render memory into prompt string with XML tags"""

    def get_block(self, label: str) -> Block
    def update_block_value(self, label: str, value: str)
    def list_block_labels(self) -> List[str]
```

### 1.4 Token Counting & Context Window

**TokenCounter** (`letta/services/context_window_calculator/token_counter.py`):
- Uses tiktoken-style encoding for token counting
- `count_text_tokens(text)` - Plain text tokenization
- `count_message_tokens(messages)` - Message formatting
- `count_tool_tokens(tools)` - Tool schema tokenization

**ContextWindowCalculator** (`letta/services/context_window_calculator/context_window_calculator.py:19`):
```python
class ContextWindowCalculator:
    @staticmethod
    def extract_system_components(system_message: str) -> Dict[str, Optional[str]]:
        """Parse system prompt into sections:
        - system_prompt: <base_instructions> content
        - core_memory: <memory_blocks> content
        - memory_filesystem: Git-enabled filesystem view
        - tool_usage_rules: <tool_usage_rules> section
        - directories: <directories> section (attached sources)
        """

    async def calculate_context_window(...) -> ContextWindowOverview:
        """Returns detailed breakdown of context window usage"""
```

**ContextWindowOverview** tracks (`letta/schemas/memory.py:23`):
- `context_window_size_max`: Model's max context
- `context_window_size_current`: Current token count
- `num_tokens_system`: System prompt tokens
- `num_tokens_core_memory`: Core memory tokens
- `num_tokens_messages`: Conversation history tokens
- `num_tokens_functions_definitions`: Tool schemas tokens

### 1.5 Memory Rendering to Prompts

Memory is compiled into XML-structured prompts:

```xml
<memory_blocks>
<persona>
<description>
The persona block description
</description>
<metadata>
- chars_current=150
- chars_limit=4000
</metadata>
<value>
I am a helpful AI assistant...
</value>
</persona>
<human>
...
</human>
</memory_blocks>
```

**Rendering modes**:
- Standard: All blocks rendered
- Line-numbered: For Anthropic models with `memgpt_v2_agent`, `sleeptime_agent`, `letta_v1_agent`
- Git-enabled: Structured `system/*` blocks with projection paths

---

## 2. Agent Execution System

### 2.1 Agent Main Loop Architecture

Letta agents execute via a **step-based loop** in `LettaAgent.step()` (`letta/agents/letta_agent.py:174`).

**Execution Flow**:
```
step(input_messages)
  └─> _step(agent_state, input_messages, max_steps)
        └─> for i in range(max_steps):
              ├─> _build_and_request_from_llm()     # Build prompt + call LLM
              ├─> _handle_ai_response()             # Process tool calls
              │     ├─> _execute_tool()             # Run tool via ToolExecutionManager
              │     │     └─> core_memory_append/replace()  # Memory modification
              │     │           └─> update_memory_if_changed_async()
              │     └─> _decide_continuation()     # Should we continue stepping?
              └─> _rebuild_context_window()         # If autoclear disabled
```

### 2.2 Step Execution Details

**`LettaAgent.step()`** (`letta/agents/letta_agent.py:174-211`):
1. Fetches `agent_state` with relationships (tools, memory, sources)
2. Calls `_step()` with max_steps iterations
3. Returns `LettaResponse` with messages, stop_reason, usage

**`_build_and_request_from_llm()`** (`letta/agents/letta_agent.py:1415-1477`):
1. Calls `_rebuild_memory_async()` to refresh memory in prompt
2. Filters tools by type (CUSTOM, LETTER_CORE, etc.)
3. Uses `ToolRulesSolver` to determine allowed tools
4. Builds request via `llm_client.build_request_data()`
5. Handles summarization retries on context window exceeded

**`_handle_ai_response()`** (`letta/agents/letta_agent.py:1714-1873`):
1. Validates tool call envelope
2. Checks approval requirements (ToolRulesSolver)
3. Executes tool via `_execute_tool()`
4. Packages function response
5. Decides continuation via `_decide_continuation()`
6. Persists messages to database

### 2.3 Tool Execution & Memory Modification

**Core Memory Tools** (`letta/functions/function_sets/base.py`):
```python
def core_memory_append(agent_state, label: str, content: str) -> str:
    current_value = str(agent_state.memory.get_block(label).value)
    new_value = current_value + "\n" + str(content)
    agent_state.memory.update_block_value(label=label, value=new_value)
    # Persists to DB via agent_manager.update_memory_if_changed_async()
    return new_value

def core_memory_replace(agent_state, label: str, old_content: str, new_content: str) -> str:
    current_value = str(agent_state.memory.get_block(label).value)
    if old_content not in current_value:
        raise ValueError(f"Old content not found")
    new_value = current_value.replace(str(old_content), str(new_content))
    agent_state.memory.update_block_value(label=label, value=new_value)
    return new_value
```

**Tool Execution Manager** (`letta/services/tool_executor/core_tool_executor.py`):
```python
class CoreToolExecutor:
    async def core_memory_append(self, agent_state, actor, label, content):
        if agent_state.memory.get_block(label).read_only:
            raise ValueError(f"{READ_ONLY_BLOCK_EDIT_ERROR}")
        current_value = str(agent_state.memory.get_block(label).value)
        new_value = current_value + "\n" + str(content)
        agent_state.memory.update_block_value(label=label, value=new_value)
        # KEY: Triggers async persistence + system prompt rebuild
        await self.agent_manager.update_memory_if_changed_async(
            agent_id=agent_state.id,
            new_memory=agent_state.memory,
            actor=actor
        )
        return new_value
```

### 2.4 Memory Update Flow & Prompt Regeneration

**`update_memory_if_changed_async()`** (`letta/services/agent_manager.py:1747-1801`):
```python
async def update_memory_if_changed_async(self, agent_id, new_memory, actor):
    agent_state = await self.get_agent_by_id_async(agent_id, actor, include_relationships=["memory"])
    system_message = await self.message_manager.get_message_by_id_async(
        message_id=agent_state.message_ids[0], actor=actor
    )

    # Compile new memory string
    temp_tool_rules_solver = ToolRulesSolver(agent_state.tool_rules)
    new_memory_str = new_memory.compile(
        sources=agent_state.sources,
        tool_usage_rules=temp_tool_rules_solver.compile_tool_rule_prompts(),
        max_files_open=agent_state.max_files_open,
        llm_config=agent_state.llm_config,
    )

    # Only update if memory actually changed
    if new_memory_str not in system_message.content[0].text:
        # Persist changed blocks to DB
        for label in new_memory.list_block_labels():
            if label in agent_state.memory.list_block_labels():
                updated_value = new_memory.get_block(label).value
                if updated_value != agent_state.memory.get_block(label).value:
                    block_id = new_memory.get_block(label).id
                    await self.block_manager.update_block_async(
                        block_id=block_id,
                        block_update=BlockUpdate(value=updated_value),
                        actor=actor
                    )

        # Rebuild system prompt in DB
        await self.rebuild_system_prompt_async(agent_id=agent_id, actor=actor)

    return agent_state
```

**System Prompt Rebuild** (`letta/services/agent_manager.py:1523-1599`):
```python
async def rebuild_system_prompt_async(self, agent_id, actor, force=False):
    agent_state = await self.get_agent_by_id_async(agent_id, ...)
    curr_system_message = await self.message_manager.get_message_by_id_async(
        message_id=agent_state.message_ids[0], actor=actor
    )

    # Compile new system message string
    new_system_message_str = compile_system_message(
        system_prompt=agent_state.system,
        in_context_memory=agent_state.memory,
        in_context_memory_last_edit=memory_edit_timestamp,
        timezone=agent_state.timezone,
        ...
    )

    # Diff and swap if changed
    if diff exists:
        message = PydanticMessage.dict_to_message(
            openai_message_dict={"role": "system", "content": new_system_message_str}
        )
        await self.message_manager.update_message_by_id(
            message_id=curr_system_message.id,
            message_update=MessageUpdate(**message.model_dump()),
            actor=actor
        )
```

### 2.5 Continuation Decision Logic

**`_decide_continuation()`** (`letta/agents/letta_agent.py:1875-1919`):
```python
def _decide_continuation(self, agent_state, request_heartbeat, tool_call_name,
                         tool_rule_violated, tool_rules_solver, is_final_step):
    continue_stepping = request_heartbeat  # Default: continue if heartbeat requested

    if tool_rule_violated:
        continue_stepping = True  # Must continue to report violation
    else:
        tool_rules_solver.register_tool_call(tool_call_name)

        if tool_rules_solver.is_terminal_tool(tool_call_name):
            continue_stepping = False  # Terminal tool ends turn
        elif tool_rules_solver.has_children_tools(tool_call_name):
            continue_stepping = True   # Need to call child tools
        elif tool_rules_solver.is_continue_tool(tool_call_name):
            continue_stepping = True   # Explicit continue

    # Hard stops
    if is_final_step:
        continue_stepping = False  # Max steps reached

    return continue_stepping, heartbeat_reason, stop_reason
```

---

## 3. Persistence & Context Window Management

### 3.1 Database Schema Design

**Agent Model** (`letta/orm/agent.py:45`):
```python
class Agent(SqlalchemyBase, OrganizationMixin, ProjectMixin, TemplateEntityMixin, TemplateMixin):
    __tablename__ = "agents"

    id: Mapped[str]                  # Primary key "agent-{uuid}"
    agent_type: Mapped[Optional[AgentType]]
    system: Mapped[Optional[str]]    # System prompt template

    # In-context memory reference (JSON list of message IDs)
    message_ids: Mapped[Optional[List[str]]]

    # LLM/Embedding configs (JSON columns)
    llm_config: Mapped[Optional[LLMConfig]]
    embedding_config: Mapped[Optional[EmbeddingConfig]]
    compaction_settings: Mapped[Optional[dict]]

    # Relationships
    core_memory: Mapped[List["Block"]]    # Many-to-many via blocks_agents
    tools: Mapped[List["Tool"]]           # Many-to-many via tools_agents
    sources: Mapped[List["Source"]]        # Many-to-many via sources_agents
    conversations: Mapped[List["Conversation"]]
```

**Block-Agent Relationship** (`letta/orm/blocks_agents.py`):
```python
class BlocksAgents(SqlalchemyBase):
    __tablename__ = "blocks_agents"
    block_id: Mapped[str]  # FK to Block
    agent_id: Mapped[str]  # FK to Agent
    # Composite PK ensures one block per agent
```

### 3.2 Cross-Session Persistence

**Session Persistence Mechanism**:
1. **Agent State**: Persisted in `agents` table
2. **Core Memory Blocks**: Persisted in `blocks` table, linked via `blocks_agents`
3. **System Prompt**: Stored as message in `messages` table, referenced by `message_ids[0]`
4. **Recall Memory**: Messages stored in `messages` table, referenced by `message_ids`

**AgentState Hydration** (`letta/services/agent_manager.py`):
```python
async def get_agent_by_id_async(self, agent_id, actor, include_relationships=None):
    # Loads agent from DB
    agent = await AgentModel.read_async(db_session=session, identifier=agent_id, actor=actor)

    # Hydrates relationships based on include_relationships
    if "memory" in include_relationships:
        # Loads blocks via blocks_agents relationship
        blocks = await block_manager.get_blocks_async(actor=actor, ...)
        agent_state.memory = Memory(blocks=blocks, ...)

    # Loads system message
    system_message = await message_manager.get_message_by_id_async(
        message_id=agent.message_ids[0], actor=actor
    )

    return agent_state
```

### 3.3 Context Window Management Strategies

**Summarizer** (`letta/services/summarizer/summarizer.py:36`):
```python
class Summarizer:
    def __init__(self, mode: SummarizationMode,
                 message_buffer_limit: int = 10,
                 message_buffer_min: int = 3,
                 partial_evict_summarizer_percentage: float = 0.30,
                 ...):
        self.mode = mode
        self.message_buffer_limit = message_buffer_limit
        self.message_buffer_min = message_buffer_min

    async def summarize(self, in_context_messages, new_letta_messages,
                       force=False, clear=False):
        if self.mode == SummarizationMode.STATIC_MESSAGE_BUFFER:
            return self._static_buffer_summarization(...)
        elif self.mode == SummarizationMode.PARTIAL_EVICT_MESSAGE_BUFFER:
            return await self._partial_evict_buffer_summarization(...)
```

**Static Buffer Mode** (`letta/services/summarizer/summarizer.py:244-300`):
1. Combines existing messages + new messages
2. If count > buffer_limit, evicts oldest messages
3. Retains at least `message_buffer_min` recent messages
4. Triggers background summarization of evicted messages
5. Injects summary message at position 1 (after system)

**Partial Evict Mode** (`letta/services/summarizer/summarizer.py:136-242`):
1. Keeps most recent `partial_evict_summarizer_percentage` of messages
2. Summarizes older messages into a summary at position 1
3. More aggressive eviction than static buffer

### 3.4 Context Window Rebuild

**`_rebuild_context_window()`** (`letta/agents/letta_agent.py:1540-1618`):
```python
async def _rebuild_context_window(self, in_context_messages, new_letta_messages,
                                  llm_config, total_tokens, force=False, run_id=None):
    if agent_state.message_buffer_autoclear:
        return new_letta_messages  # No rebuilding needed

    # Calculate context window usage
    if total_tokens > (llm_config.context_window * 0.8):
        # Trigger summarization
        new_in_context_messages, _updated = await self.summarizer.summarize(
            in_context_messages=in_context_messages,
            new_letta_messages=new_letta_messages,
            run_id=run_id,
            force=True  # Force summarize on high usage
        )
    else:
        # Append new messages normally
        new_in_context_messages = in_context_messages + new_letta_messages

    # Persist updated message IDs
    await self.agent_manager.update_message_ids_async(
        agent_id=self.agent_id,
        message_ids=[m.id for m in new_in_context_messages],
        actor=self.actor
    )

    return new_in_context_messages
```

---

## 4. Key Design Patterns

### 4.1 Optimistic Locking for Concurrent Updates

Blocks use **version-based optimistic locking**:
```python
version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
__mapper_args__: ClassVar[dict] = {"version_id_col": version}
```

This prevents lost updates when multiple agent steps modify the same block concurrently.

### 4.2 Memory- System Prompt Synchronization

Memory changes trigger a **two-phase update**:
1. **Immediate**: Update in-memory `agent_state.memory`
2. **Async**: Persist changed blocks to DB, rebuild system prompt

The system prompt rebuild uses **substring comparison** to detect actual changes:
```python
if new_memory_str not in curr_system_message.content:
    # Only rebuild if memory actually changed
    await self.rebuild_system_prompt_async(...)
```

### 4.3 Tool Execution Isolation

Tools are executed via **ToolExecutionManager** which:
1. Decrypts environment variables for sandbox
2. Routes to appropriate executor (Core, Sandbox, etc.)
3. Captures execution results with success/error status
4. Handles rollback on failure

### 4.4 Step-Based Execution with State Machine

Agent execution uses a **StepProgression state machine**:
```python
class StepProgression(Enum):
    START = auto()           # Step initiated
    STREAM_RECEIVED = auto() # LLM response started
    RESPONSE_RECEIVED = auto() # Full response received
    STEP_LOGGED = auto()     # Step recorded in DB
    FINISHED = auto()        # Step completed
```

This enables proper error handling at each stage and recovery from partial failures.

### 4.5 Message ID-Based In-Context Memory

Instead of loading all messages into memory, Letta uses **message ID references**:
```python
# In Agent model
message_ids: Mapped[Optional[List[str]]]  # JSON array of message IDs

# In context window calculation
messages = await message_manager.get_messages_by_ids_async(
    message_ids=agent_state.message_ids[1:],  # Skip system message
    actor=actor
)
in_context_messages = [system_message, *messages]
```

This allows:
- Efficient retrieval of large conversation histories
- Automatic context window management via message ID trimming
- Persistent cross-session context

---

## 5. Key File Reference

| Component | File Path |
|-----------|-----------|
| Memory Schema | `letta/schemas/memory.py` |
| Block Schema | `letta/schemas/block.py` |
| Block ORM | `letta/orm/block.py` |
| Block Manager | `letta/services/block_manager.py` |
| Agent Manager | `letta/services/agent_manager.py` |
| LettaAgent | `letta/agents/letta_agent.py` |
| Tool Executor | `letta/services/tool_executor/core_tool_executor.py` |
| Summarizer | `letta/services/summarizer/summarizer.py` |
| Context Window Calculator | `letta/services/context_window_calculator/context_window_calculator.py` |
| Token Counter | `letta/services/context_window_calculator/token_counter.py` |
| Agent ORM | `letta/orm/agent.py` |
| Message Manager | `letta/services/message_manager.py` |
| Message ORM | `letta/orm/message.py` |

---

## 6. Data Flow Summary

```
User Input
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ LettaAgent.step()                                            │
│   │                                                          │
│   ├─> 1. Fetch agent_state (memory, tools, sources)          │
│   │                                                          │
│   ├─> 2. For each step (max_steps):                         │
│   │     │                                                     │
│   │     ├─> _build_and_request_from_llm()                    │
│   │     │     │                                              │
│   │     │     ├─> _rebuild_memory_async()                    │
│   │     │     │     └─> Memory.compile() → prompt string      │
│   │     │     │                                              │
│   │     │     └─> LLM API call                               │
│   │     │                                                     │
│   │     ├─> _handle_ai_response()                            │
│   │     │     │                                              │
│   │     │     ├─> Tool validation (approval, rules)           │
│   │     │     │                                              │
│   │     │     ├─> _execute_tool()                            │
│   │     │     │     │                                        │
│   │     │     │     └─> core_memory_append/replace()          │
│   │     │     │           │                                  │
│   │     │     │           └─> update_memory_if_changed_async()│
│   │     │     │                 │                            │
│   │     │     │                 ├─> Persist blocks to DB      │
│   │     │     │                 └─> rebuild_system_prompt()   │
│   │     │     │                      └─> Update message[0]   │
│   │     │     │                                              │
│   │     │     └─> _decide_continuation()                     │
│   │     │           └─> Continue if heartbeat/child tools     │
│   │     │                                                     │
│   │     └─> _rebuild_context_window() (if not autoclear)     │
│   │           └─> summarizer.summarize() if over limit       │
│   │                                                          │
│   └─> 3. Return LettaResponse                                │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
Response + Updated Memory State (persisted)
```
