# LangChain Cheatsheet — stuff to remember

My own quick-recall notes from going through 1_Basic → 2_Messages → 3_Structured_Output.
Read this before an interview or before I forget everything lol.

---

## 1. Why LangChain exists (the one-liner to say in an interview)

> "LangChain gives every LLM provider the same interface (`.invoke()`, `.stream()`, `.batch()`),
> plus reusable building blocks (prompts, messages, structured output, memory, chains) so I'm
> not locked into one provider's SDK and not rewriting boilerplate every time."

Raw SDK (`groq`, `openai`) = tied to that one provider's response shape.
LangChain wrapper (`ChatGroq`, `ChatOpenAI`, `ChatAnthropic`) = same code, swap the class, done.

---

## 2. Chat Models

```python
from langchain_groq import ChatGroq

llm = ChatGroq(model="llama-3.3-70b-versatile")
response = llm.invoke("Bro, tell me a funfact")
response.content          # the actual text
response.response_metadata # tokens, model name, finish_reason etc
```

- `.invoke()` → single call, get one `AIMessage` back.
- Swap `ChatGroq` → `ChatOpenAI` / `ChatAnthropic` and the rest of the code doesn't change. **This is the whole point.**

---

## 3. Messages — the role system

| Class | Role | Purpose |
|---|---|---|
| `SystemMessage` | system | sets behavior/persona, invisible to the "conversation" |
| `HumanMessage` | user | what the user typed |
| `AIMessage` | assistant | what the model replied (used to feed history back in) |

```python
from langchain_core.messages import SystemMessage, HumanMessage

messages = [
    SystemMessage(content="You are a gen-z assistant who answers funny"),
    HumanMessage(content="Bro, tell me a funfact")
]
llm.invoke(messages).content
```

**Remember:** this mirrors the raw `{"role": "system"/"user"/"assistant", "content": ...}` shape every
provider's API uses under the hood. LangChain message classes are just typed wrappers around that.

---

## 4. Prompt Templates — don't hardcode strings

### `PromptTemplate` — single string, plain (non-chat) prompt

```python
from langchain_core.prompts import PromptTemplate

template = PromptTemplate.from_template("write a fun fact about {topic}")
prompt = template.invoke({"topic": "AI"})
llm.invoke(prompt).content
```

### `ChatPromptTemplate` — role-based, for chat models

```python
from langchain_core.prompts import ChatPromptTemplate

template = ChatPromptTemplate.from_messages([
    ("system", "You are a {tone} assistant"),
    ("user", "write a fun fact about {topic}")
])
prompt = template.invoke({"topic": "space", "tone": "sarcastic"})
llm.invoke(prompt).content
```

**Why templates over f-strings (say this in interviews):**
- Reusable — define once, fill in different inputs every call.
- Validates required variables — missing one throws an error instead of silently sending garbage.
- Composable into chains: `prompt | llm | parser`.
- Can parameterize *behavior* too, not just content (see the `{tone}` example — persona itself becomes dynamic).

---

## 5. Structured Output — making the model return usable data, not prose

**Problem:** default LLM output = free text. Can't reliably `json.loads()` it, keys might typo,
model might wrap it in ` ```json ` fences.

**Naive fix (risky):** just ask nicely in the prompt for key-value/JSON format. Works sometimes, breaks in prod.

**Real fix:** `llm.with_structured_output(schema)` — forces the model's output into a schema
(uses the provider's native function-calling / tool-schema under the hood).

### Option A — Pydantic (preferred for real projects)

```python
from pydantic import BaseModel, Field

class JokeSchema(BaseModel):
    setup: str = Field(description="The setup for the joke")
    punchline: str = Field(description="The punchline for the joke")

structured_llm = llm.with_structured_output(JokeSchema)
structured_llm.invoke("tell me a joke")   # returns a validated JokeSchema object
```

### Option B — TypedDict (lightweight, quick scripts)

```python
from typing import TypedDict

class JokeSchemaTD(TypedDict):
    setup: str
    punchline: str

structured_llm = llm.with_structured_output(JokeSchemaTD)
structured_llm.invoke("tell me a joke")   # returns a plain dict, no validation
```

### Pydantic vs TypedDict — the interview table

| | Pydantic | TypedDict |
|---|---|---|
| Runtime validation | ✅ | ❌ (just a type hint) |
| `Field(description=...)` to guide the model | ✅ | ❌ |
| Return type | validated object | plain dict |
| Best for | production / anything downstream depends on it | quick prototypes |

---

## 6. The mental model to keep

```
Raw string prompt        →  PromptTemplate       (templated single string)
Role-based messages      →  ChatPromptTemplate   (templated chat turns)
Free-text output         →  with_structured_output(schema)  (guaranteed shape)
Provider-specific SDK    →  ChatModel wrapper (ChatGroq/ChatOpenAI/...)  (swap providers freely)
```

That's basically 80% of "why LangChain" in one diagram.
