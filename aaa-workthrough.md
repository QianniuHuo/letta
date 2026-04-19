# Letta Architecture Analysis Workthrough

## 分析目标
针对开源项目Letta进行渐进式层级分析，建立AGENTS.md文档。
重点关注：
1. 记忆管理机制：内存分层架构、数据库设计、Memory Blocks建模、token计数和长度限制
2. Agent执行机制：main loop设计、自主修改记忆、原子化更新本地内存、触发提示词重新生成、跨会话持久化

---

## 一、数据库层分析 (Database Layer)

### 1.1 核心表结构

#### Agent表 (`letta/orm/agent.py`)
```python
class Agent(SqlalchemyBase, ...):
    __tablename__ = "agents"

    # 核心字段
    id: Mapped[str]  # Primary key "agent-{uuid}"
    system: Mapped[str]  # System prompt模板
    message_ids: Mapped[Optional[List[str]]]  # 消息ID列表 (JSON)

    # 配置
    llm_config: Mapped[Optional[LLMConfig]]  # LLM配置
    embedding_config: Mapped[Optional[EmbeddingConfig]]  # Embedding配置
    compaction_settings: Mapped[Optional[dict]]  # 压缩设置

    # 关系
    core_memory: Mapped[List["Block"]]  # 通过blocks_agents关联
    tools: Mapped[List["Tool"]]  # 通过tools_agents关联
```

**关键设计**：`message_ids` 是JSON数组，存储消息ID而非消息内容本身。
- `message_ids[0]` = 系统消息（包含系统提示词+内存编译结果）
- `message_ids[1:]` = 对话历史

#### Block表 (`letta/orm/block.py`)
```python
class Block(OrganizationMixin, SqlalchemyBase, ...):
    __tablename__ = "block"

    label: Mapped[str]  # "human", "persona", "system/human"
    value: Mapped[str]  # 文本内容
    limit: Mapped[BigInteger]  # 字符限制 (默认4000)
    description: Mapped[Optional[str]]  # 描述
    read_only: Mapped[bool]  # 只读标记
    version: Mapped[int]  # 乐观锁版本号

    # 关系
    agents: Mapped[List["Agent"]]  # 多对多关联
```

**关键设计**：
1. **乐观锁**：通过 `version` 字段实现并发控制
2. **多对多关系**：通过 `blocks_agents` 中间表关联

#### Blocks_Agents中间表 (`letta/orm/blocks_agents.py`)
```python
class BlocksAgents(SqlalchemyBase):
    __tablename__ = "blocks_agents"
    block_id: Mapped[str]  # FK to Block
    agent_id: Mapped[str]  # FK to Agent
    # Composite PK: (block_id, agent_id)
```

### 1.2 数据库设计模式

**模式：多对多关联 + 乐观锁**
- 一个Block可以关联多个Agent（共享内存块）
- 一个Agent可以有多个Block（个性化内存）
- `version`字段防止并发更新冲突

---

## 二、内存管理层分析 (Memory Layer)

### 2.1 内存类型分层

| 类型 | 用途 | 存储 | 访问方式 |
|------|------|------|----------|
| **Core Memory** | 工作内存 | Block表 | 直接读写 |
| **Recall Memory** | 对话历史 | Message表 | ID引用+向量搜索 |
| **Archival Memory** | 长期存储 | Passage表 | 语义搜索 |

### 2.2 Block的Pydantic模型 (`letta/schemas/block.py`)

```python
class Block(BaseBlock):
    id: str  # 自动生成 "block-{uuid}"
    label: str  # 块标签
    value: str  # 内容
    limit: int  # 字符限制
    description: Optional[str]
    read_only: bool = False
    tags: Optional[List[str]]
```

### 2.3 Memory类层次结构

```
Memory (BaseModel)
├── BasicBlockMemory
│   └── ChatMemory (默认: persona + human块)
└── (Git-enabled变体)
```

**Memory类核心方法** (`letta/schemas/memory.py`):
```python
class Memory(BaseModel):
    blocks: List[Block]
    file_blocks: List[FileBlock]

    def compile(self, tool_usage_rules, sources, max_files_open, llm_config, client_skills) -> str:
        """编译内存为prompt字符串"""

    def get_block(self, label: str) -> Block
    def update_block_value(self, label: str, value: str)
    def list_block_labels(self) -> List[str]
```

### 2.4 内存渲染机制

**Memory.compile()** 生成XML格式prompt：

```xml
<memory_blocks>
<persona>
<description>The persona block</description>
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

**渲染模式**：
- 标准模式：所有块
- 行号模式：Anthropic模型
- Git模式：`system/*` 结构化路径

---

## 三、Token计数与上下文窗口 (Context Window)

### 3.1 TokenCounter (`letta/services/context_window_calculator/token_counter.py`)

```python
class TokenCounter:
    def count_text_tokens(text) -> int
    def count_message_tokens(messages) -> int
    def count_tool_tokens(tools) -> int
```

### 3.2 ContextWindowCalculator (`letta/services/context_window_calculator/context_window_calculator.py`)

```python
class ContextWindowCalculator:
    @staticmethod
    def extract_system_components(system_message: str) -> Dict[str, Optional[str]]:
        """解析system message为各组成部分"""

    async def calculate_context_window(...) -> ContextWindowOverview:
        """返回上下文窗口使用详情"""
```

### 3.3 ContextWindowOverview跟踪指标

```python
class ContextWindowOverview(BaseModel):
    context_window_size_max: int  # 模型最大上下文
    context_window_size_current: int  # 当前token数
    num_tokens_system: int  # 系统提示词token
    num_tokens_core_memory: int  # 核心内存token
    num_tokens_messages: int  # 消息历史token
    num_tokens_functions_definitions: int  # 工具定义token
```

---

## 四、Agent执行层分析 (Agent Execution Layer)

### 4.1 Main Loop架构

**入口**：`LettaAgent.step()` (`letta/agents/letta_agent.py:174`)

```
step(input_messages)
  └─> _step(agent_state, input_messages, max_steps)
        └─> for i in range(max_steps):
              ├─> _build_and_request_from_llm()
              │    ├─> _rebuild_memory_async()
              │    │    └─> Memory.compile() → prompt
              │    └─> LLM API调用
              ├─> _handle_ai_response()
              │    ├─> 工具验证
              │    ├─> _execute_tool()
              │    │    └─> core_memory_append/replace()
              │    │         └─> update_memory_if_changed_async()
              │    └─> _decide_continuation()
              └─> _rebuild_context_window()
```

### 4.2 内存修改原子化流程

**核心内存修改** (`letta/services/tool_executor/core_tool_executor.py:319`):

```python
async def core_memory_append(self, agent_state, actor, label, content):
    # 1. 内存中更新
    new_value = current_value + "\n" + content
    agent_state.memory.update_block_value(label=label, value=new_value)

    # 2. 触发持久化
    await self.agent_manager.update_memory_if_changed_async(
        agent_id=agent_state.id,
        new_memory=agent_state.memory,
        actor=actor
    )
```

**update_memory_if_changed_async** (`letta/services/agent_manager.py:1747`):

```python
async def update_memory_if_changed_async(self, agent_id, new_memory, actor):
    # 1. 获取当前状态
    agent_state = await self.get_agent_by_id_async(agent_id, ...)
    system_message = await self.message_manager.get_message_by_id_async(...)

    # 2. 编译新内存字符串
    new_memory_str = new_memory.compile(...)

    # 3. 检查是否真的改变了（子串比较）
    if new_memory_str not in system_message.content[0].text:
        # 4. 只更新实际改变的块
        for label in new_memory.list_block_labels():
            if updated_value != old_value:
                await self.block_manager.update_block_async(...)

        # 5. 重建系统提示词
        await self.rebuild_system_prompt_async(agent_id=agent_id, actor=actor)
```

### 4.3 系统提示词重建 (`letta/services/agent_manager.py:1523`)

```python
async def rebuild_system_prompt_async(self, agent_id, actor, force=False):
    # 1. 获取当前系统消息
    curr_system_message = await self.message_manager.get_message_by_id_async(...)

    # 2. 编译新系统消息
    new_system_message_str = compile_system_message(
        system_prompt=agent_state.system,
        in_context_memory=agent_state.memory,
        ...
    )

    # 3. 比较差异
    if diff exists:
        # 4. 更新消息
        await self.message_manager.update_message_by_id(
            message_id=curr_system_message.id,
            message_update=MessageUpdate(...),
            actor=actor
        )
```

### 4.4 继续决策逻辑 (`letta/agents/letta_agent.py:1875`)

```python
def _decide_continuation(self, agent_state, request_heartbeat, tool_call_name, ...):
    continue_stepping = request_heartbeat  # 默认：心跳请求则继续

    if tool_rule_violated:
        continue_stepping = True  # 违规必须报告
    else:
        if is_terminal_tool(tool_call_name):
            continue_stepping = False  # 终端工具结束
        elif has_children_tools(tool_call_name):
            continue_stepping = True   # 需要调用子工具
        elif is_continue_tool(tool_call_name):
            continue_stepping = True   # 显式继续

    if is_final_step:
        continue_stepping = False  # 达到最大步数

    return continue_stepping, heartbeat_reason, stop_reason
```

---

## 五、上下文窗口管理 (Context Window Management)

### 5.1 Summarizer (`letta/services/summarizer/summarizer.py`)

```python
class Summarizer:
    def __init__(self, mode: SummarizationMode, ...):
        self.mode = mode
        self.message_buffer_limit = 10
        self.message_buffer_min = 3
        self.partial_evict_summarizer_percentage = 0.30

    async def summarize(self, in_context_messages, new_letta_messages, force=False, ...):
        if self.mode == SummarizationMode.STATIC_MESSAGE_BUFFER:
            return self._static_buffer_summarization(...)
        elif self.mode == SummarizationMode.PARTIAL_EVICT_MESSAGE_BUFFER:
            return await self._partial_evict_buffer_summarization(...)
```

### 5.2 静态缓冲区模式

1. 组合现有消息 + 新消息
2. 如果超过buffer_limit，驱逐最旧消息
3. 保留至少 `message_buffer_min` 条最近消息
4. 后台汇总被驱逐的消息
5. 在位置1（系统消息后）注入摘要

### 5.3 部分驱逐模式

1. 保留最近 `partial_evict_summarizer_percentage` % 的消息
2. 将旧消息汇总为位置1的摘要

---

## 六、跨会话持久化机制

### 6.1 持久化组件

| 组件 | 存储位置 |
|------|----------|
| Agent状态 | `agents` 表 |
| 核心内存块 | `blocks` 表 + `blocks_agents` |
| 系统提示词 | `messages` 表 (`message_ids[0]`) |
| 对话历史 | `messages` 表 (`message_ids[1:]`) |

### 6.2 AgentState恢复流程

```python
async def get_agent_by_id_async(self, agent_id, actor, include_relationships=None):
    # 1. 从DB加载Agent
    agent = await AgentModel.read_async(...)

    # 2. 加载关系
    if "memory" in include_relationships:
        blocks = await block_manager.get_blocks_async(...)
        agent_state.memory = Memory(blocks=blocks, ...)

    # 3. 加载系统消息
    system_message = await message_manager.get_message_by_id_async(
        message_id=agent.message_ids[0]
    )

    return agent_state
```

### 6.3 Message ID引用模式

```python
# Agent表中
message_ids: List[str]  # JSON数组，存储消息ID

# 上下文窗口计算时
messages = await message_manager.get_messages_by_ids_async(
    message_ids=agent_state.message_ids[1:]
)
in_context_messages = [system_message, *messages]
```

**优点**：
- 高效检索大量对话历史
- 通过消息ID修剪自动管理上下文窗口
- 跨会话持久化上下文

---

## 七、关键设计模式总结

### 7.1 乐观锁 (Optimistic Locking)
```python
version: Mapped[int]
__mapper_args__ = {"version_id_col": version}
```
防止并发更新丢失。

### 7.2 内存-系统提示词同步
```python
if new_memory_str not in curr_system_message.content:
    await self.rebuild_system_prompt_async(...)
```
通过子串比较检测变更，触发两阶段更新。

### 7.3 步骤执行状态机
```python
class StepProgression(Enum):
    START → STREAM_RECEIVED → RESPONSE_RECEIVED → STEP_LOGGED → FINISHED
```
每个阶段的错误处理和部分失败恢复。

---

## 八、数据流总览图

```
用户输入
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ LettaAgent.step()                                           │
│   │                                                         │
│   ├─> 1. 获取agent_state (memory, tools, sources)           │
│   │                                                         │
│   ├─> 2. 循环执行 (max_steps):                               │
│   │     │                                                   │
│   │     ├─> _build_and_request_from_llm()                   │
│   │     │     │                                             │
│   │     │     ├─> _rebuild_memory_async()                   │
│   │     │     │     └─> Memory.compile() → prompt字符串      │
│   │     │     │                                             │
│   │     │     └─> LLM API调用                               │
│   │     │                                                   │
│   │     ├─> _handle_ai_response()                           │
│   │     │     │                                             │
│   │     │     ├─> 工具验证 (approval, rules)                 │
│   │     │     │                                             │
│   │     │     ├─> _execute_tool()                           │
│   │     │     │     │                                       │
│   │     │     │     └─> core_memory_append/replace()        │
│   │     │     │           │                                 │
│   │     │     │           └─> update_memory_if_changed_async()│
│   │     │     │                 │                           │
│   │     │     │                 ├─> 持久化blocks到DB         │
│   │     │     │                 └─> rebuild_system_prompt() │
│   │     │     │                      └─> 更新message[0]      │
│   │     │     │                                             │
│   │     │     └─> _decide_continuation()                    │
│   │     │           └─> 心跳/子工具则继续                     │
│   │     │                                                   │
│   │     └─> _rebuild_context_window() (如果未autoclear)      │
│   │           └─> 超过限制则summarizer.summarize()           │
│   │                                                         │
│   └─> 3. 返回LettaResponse                                  │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
响应 + 更新的内存状态 (已持久化)
```

---

## 九、关键文件索引

| 组件 | 文件路径 |
|------|----------|
| 内存Schema | `letta/schemas/memory.py` |
| Block Schema | `letta/schemas/block.py` |
| Block ORM | `letta/orm/block.py` |
| Block Manager | `letta/services/block_manager.py` |
| Agent Manager | `letta/services/agent_manager.py` |
| LettaAgent | `letta/agents/letta_agent.py` |
| 工具执行器 | `letta/services/tool_executor/core_tool_executor.py` |
| 汇总器 | `letta/services/summarizer/summarizer.py` |
| 上下文窗口计算器 | `letta/services/context_window_calculator/context_window_calculator.py` |
| Token计数器 | `letta/services/context_window_calculator/token_counter.py` |
| Agent ORM | `letta/orm/agent.py` |
| Message Manager | `letta/services/message_manager.py` |
| Message ORM | `letta/orm/message.py` |

---

## 分析结论

Letta的架构设计体现了以下核心思想：

1. **分层内存**：Core/Recall/Archival分离，每层有明确的职责和访问模式
2. **Block抽象**：灵活的键值存储，支持标签和权限控制
3. **原子化更新**：内存变更触发两阶段更新（内存+系统提示词）
4. **ID引用模式**：通过消息ID而非内容实现高效检索和持久化
5. **主动上下文管理**：自动汇总和上下文窗口压缩
6. **状态机执行**：每个步骤有明确的状态转换和错误处理
