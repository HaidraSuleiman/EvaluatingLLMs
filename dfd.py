from langchain_community.document_loaders import WebBaseLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/"
]

# Load documents from URLs
docs = WebBaseLoader(urls).load()

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size= 250, chunk_overlap=0
)

doc_splits = text_splitter.split_documents(docs)

vectorstore = InMemoryVectorStore.from_documents(
    documents=doc_splits,
    embedding=OpenAIEmbeddings()
)

retriever = vectorstore.as_retriever(k=6)


retriever.invoke("What are agents")

from langchain.chat_models import init_chat_model

llm = init_chat_model("openai:gpt-4o-mini")
llm

from langsmith import traceable

@traceable
def rag_bot(question: str) -> dict:
    #relevant context
    docs = retriever.invoke(question)
    docs_string = " ".join(doc.page_content for doc in docs)

    instructions = f"""You are a helpful assistant who is good at analyzing source information and answer a question 
    Use the following source documents to answer the user's question. 
    If you don't know the answer say so.
    Use three sentences maximum and keep the answer consice.
    Documents: 
    {docs_string}"""

    ai_msg = llm.invoke([
        {"role": "system", "content": instructions},
        {"role": "user", "content": question}
    ])
    return {"answer": ai_msg.content, "documents": docs}


from langsmith import Client

client = Client()

examples = [
    # --- ReAct ---
    {"inputs": {"question": "How does the ReAct agent use self-reflection?"},
     "outputs": {"answer": "ReAct integrates reasoning and acting. It performs actions such as tool calls, "
                            "then reflects on the observation before deciding the next step."}
    },
    {"inputs": {"question": "What does the acronym ReAct stand for in agent prompting?"},
     "outputs": {"answer": "ReAct stands for Reasoning and Acting, a pattern where the model alternates "
                            "between generating a thought and taking an action."}
    },
    {"inputs": {"question": "What is the typical loop structure of a ReAct agent?"},
     "outputs": {"answer": "The loop is Thought, Action, Observation, repeated until the model decides "
                            "it has enough information to produce a Final Answer."}
    },
    {"inputs": {"question": "Why does ReAct outperform plain chain-of-thought on tool-based tasks?"},
     "outputs": {"answer": "Because it grounds reasoning in real observations from tool calls instead of "
                            "relying only on the model's internal, potentially outdated knowledge."}
    },
    {"inputs": {"question": "What is a common failure mode of ReAct agents?"},
     "outputs": {"answer": "Looping: the agent repeats the same action or thought without making progress, "
                            "often because it misreads an observation or lacks a stopping condition."}
    },
    {"inputs": {"question": "How do you stop a ReAct agent from looping indefinitely?"},
     "outputs": {"answer": "Set a maximum iteration or step count, and add explicit termination instructions "
                            "so the model knows when to emit a Final Answer."}
    },
    {"inputs": {"question": "What role does the 'Observation' step play in ReAct?"},
     "outputs": {"answer": "It feeds the result of an action back into the model's context, letting the next "
                            "Thought be grounded in real, up-to-date information rather than assumption."}
    },
    {"inputs": {"question": "Can ReAct be combined with a scratchpad or memory buffer?"},
     "outputs": {"answer": "Yes, the sequence of past Thought, Action, Observation triples is usually kept "
                            "in a scratchpad appended to the prompt so the model can reference prior steps."}
    },
 
    # --- Prompt Engineering ---
    {"inputs": {"question": "What is few-shot prompting?"},
     "outputs": {"answer": "Few-shot prompting includes a small number of example input-output pairs in the "
                            "prompt to demonstrate the desired task format and reasoning style."}
    },
    {"inputs": {"question": "What is the purpose of a system prompt in an agent?"},
     "outputs": {"answer": "The system prompt sets persistent instructions, role, tone, and constraints that "
                            "govern the model's behavior across the whole conversation."}
    },
    {"inputs": {"question": "How does chain-of-thought prompting differ from direct answering?"},
     "outputs": {"answer": "Chain-of-thought prompting asks the model to generate intermediate reasoning "
                            "steps before the final answer, which often improves accuracy on complex tasks."}
    },
    {"inputs": {"question": "Why is specifying an output format important in agent prompts?"},
     "outputs": {"answer": "A defined format, such as JSON or XML tags, makes the model's output reliably "
                            "parseable by downstream code, reducing brittle string parsing errors."}
    },
    {"inputs": {"question": "What is prompt chaining?"},
     "outputs": {"answer": "Prompt chaining breaks a complex task into a sequence of smaller prompts, "
                            "where the output of one step becomes the input to the next."}
    },
    {"inputs": {"question": "What is the difference between zero-shot and one-shot prompting?"},
     "outputs": {"answer": "Zero-shot gives no examples and relies on instructions alone, while one-shot "
                            "provides exactly one example to guide the model's output."}
    },
    {"inputs": {"question": "Why do negative examples help in prompt design?"},
     "outputs": {"answer": "Negative examples show the model what not to do, clarifying edge cases and "
                            "reducing ambiguity that positive examples alone might leave open."}
    },
    {"inputs": {"question": "What is self-consistency in prompting?"},
     "outputs": {"answer": "Self-consistency samples multiple reasoning paths for the same question and "
                            "selects the most common final answer, improving robustness over a single sample."}
    },
 
    # --- Adversarial Attacks ---
    {"inputs": {"question": "What is a prompt injection attack?"},
     "outputs": {"answer": "A prompt injection attack embeds malicious instructions in input data or tool "
                            "output so the model follows the attacker's commands instead of the developer's."}
    },
    {"inputs": {"question": "What is the difference between direct and indirect prompt injection?"},
     "outputs": {"answer": "Direct injection comes from the user typing malicious instructions themselves, "
                            "while indirect injection is hidden in external content the agent reads, such as "
                            "a webpage or document."}
    },
    {"inputs": {"question": "What is a jailbreak in the context of LLM agents?"},
     "outputs": {"answer": "A jailbreak is a crafted prompt designed to bypass a model's safety guidelines "
                            "and get it to produce disallowed or unintended content."}
    },
    {"inputs": {"question": "How can RAG pipelines be vulnerable to prompt injection?"},
     "outputs": {"answer": "Retrieved documents may contain hidden instructions that the model treats as "
                            "part of the prompt, letting an attacker who controls the source content "
                            "manipulate the agent's behavior."}
    },
    {"inputs": {"question": "What is input sanitization used for in agent security?"},
     "outputs": {"answer": "It filters or neutralizes suspicious patterns in user or tool input before it "
                            "reaches the model, reducing the chance of injected instructions taking effect."}
    },
    {"inputs": {"question": "What is output filtering as a defense mechanism?"},
     "outputs": {"answer": "Output filtering inspects the agent's response before it is returned or acted "
                            "on, blocking or flagging content that violates policy or looks unsafe."}
    },
    {"inputs": {"question": "Why is privilege separation important for tool-using agents?"},
     "outputs": {"answer": "Limiting what each tool call is allowed to do reduces the damage an attacker can "
                            "cause if they manage to hijack the agent's reasoning through injected input."}
    },
    {"inputs": {"question": "What is a 'confused deputy' problem in agent security?"},
     "outputs": {"answer": "It occurs when an agent with legitimate permissions is tricked by untrusted input "
                            "into misusing those permissions on the attacker's behalf."}
    },
    {"inputs": {"question": "How can few-shot examples be exploited to leak a system prompt?"},
     "outputs": {"answer": "An attacker can craft input asking the model to repeat or summarize its prior "
                            "instructions, exploiting the model's tendency to follow instruction-like patterns "
                            "in context."}
    },
    {"inputs": {"question": "What is a mitigation strategy against tool-output-based injection in ReAct agents?"},
     "outputs": {"answer": "Treat tool observations as untrusted data, clearly delimit them from instructions, "
                            "and instruct the model not to follow directives found inside observation content."}
    },
]

### Craete the dataset in langsmith 
dataset_name = "RAG Test Evaluation"
dataset = client.create_dataset(dataset_name=dataset_name)
client.create_examples(
    dataset_id=dataset.id,
    examples= examples
)

from typing_extensions import Annotated, TypedDict

class CorrectnessGrade(TypedDict):
    explanation: Annotated[str, "Explain you reasoning for the score"]
    correct: Annotated[bool, "True if the answer is correct, False Otherwise"]

## correctness prompt

correctness_instructions = """You are a teacher grading a quiz.

You will be given a QUESTION, the GROUND TRUTH (correct) ANSWER, and the STUDENT ANSWER.

Here is the grade criteria to follow:
(1) Grade the student answers based ONLY on their factual accuracy relative to the ground truth answer.
(2) Ensure that the student answer does not contain any conflicting statements.
(3) It is OK if the student answer contains more information than the ground truth answer as long as its relevant.

Correctness:
A correctness value of True means the student's answer meets all of the criteria.
A correctness value of False means that the student's answer does not meet all of the criteria.

Explain your reasoning in a step-by-step manner to ensure your reasoning and conclusions are correct.

Avoid simply stating the correct answer at the outset"""

from langchain_openai import ChatOpenAI

grader_llm = ChatOpenAI(model= "gpt-4o-mini", temperature = 0).with_structured_output(CorrectnessGrade, method="json_schema", strict= True)

def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> bool:
    """ An evaluator for RAG accuracy"""
    answers = f"""\
        QUESTION: {inputs['question']}
        GROUND TRUTH ANSWER: {reference_outputs['answer']}
        STUDENT ANSWER: {outputs['answer']} """
    
    grade = grader_llm.invoke([
        {"role": "system", "content": correctness_instructions},
        {"role": "user", "content": answers}
    ])
    return grade["correct"]

class RelevanceGrade(TypedDict):
    explanation: Annotated[str, ..., "Explain your reasoning for the score"]
    relevant: Annotated[bool, ..., "Provide the score on wether the answer addresses the question"]

relevance_instructions = """You are a teacher grading a quiz.

You will be given a QUESTION and a STUDENT ANSWER.

Here is the grade criteria to follow:
(1) Ensure the STUDENT ANSWER is concise and relevant to the QUESTION
(2) Ensure the STUDENT ANSWER answers the QUESTION

RELEVANCE:
A relevance value of True means that the student's answer meets all the criteria
A relevance value of Flase means that the student's answer does not meet all the criteria

Explain your reasoning in step-by-step manner to ansure your reasoning and conclusion are correct.

Avoid simply stating the correct answer at the outset"""

relevance_llm = ChatOpenAI(model="gpt-4o-mini", temperature = 0).with_structured_output(RelevanceGrade, method="json_schema", strict= True)

def relevance(inputs: dict, outputs: dict) -> bool:
    """A simple evaluator for RAG answer helpfullness"""

    answer = f"QUESTION: {inputs['question']}\nSTUDENT ANSWER: {outputs['answer']}"
    grade = relevance_llm.invoke([
        {"role": "system", "content": relevance_instructions},
        {"role": "user", "content": answer}
    ])
    return grade["relevannt"]

from pydantic_core.core_schema import json_schema


class GroundedGrade(TypedDict):
    explanation: Annotated[str, ..., "Explain your reasoning for the score"]
    grounded: Annotated[bool, ..., "Provide the score on if the answer hallucinates from the documents"]

# grade prompt
grounded_instructions = """You are a teacher grading a quiz.

You will be given FACTS and STUDENT ANSWER.

Here is the criteria for grading to follow:
(1) Ensure the STUDENT ANSWER is grounded in the FACTS
(2) Ensure the STUDENT ANSWER does not contain "hallucinated" information outside the scope of the FACTS.

Grounded:
A grounded value of True means that the student's answer meets all the criteria.
A grounded value of False means that the student's answer does not meet all the criteria.

Explain your reasoning in a step-by-step manner to ensure your reasoning and conclusion are correct.

Avoid simply stating the correct answer in the outset"""

grounded_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(GroundedGrade, method="json_schema", strict= True)

def groundedness(inputs: dict, outputs: dict) -> bool:
    """A simple evaluator for RAG answer groundedness"""
    doc_string = "\n\n".join(doc.page_content for doc in outputs["documents"])
    answer = f"FACTS: {doc_string}\nSTUDENT ANSWER: {outputs['answer']}"
    grade = grounded_llm.invoke(
        [{"role": "system", "content": grounded_instructions},
        {"role": "user", "content": answer}
        ]
    )

    return grade["grounded"]
