# RAG Evaluation
 
A notebook that builds a simple Retrieval-Augmented Generation (RAG) pipeline over a set of blog posts, then evaluates it using [LangSmith](https://www.langchain.com/langsmith) with four LLM-as-judge metrics: correctness, relevance, groundedness, and retrieval relevance.
 
## What this notebook does
 
1. **Builds a RAG pipeline**
   - Loads three of Lilian Weng's blog posts (on agents, prompt engineering, and adversarial attacks on LLMs) with `WebBaseLoader`.
   - Splits the documents into chunks (`chunk_size=250`, `chunk_overlap=0`) using `RecursiveCharacterTextSplitter.from_tiktoken_encoder`.
   - Embeds the chunks with `OpenAIEmbeddings` and stores them in an in-memory vector store (`InMemoryVectorStore`).
   - Wraps the vector store in a retriever (`k=6`).
2. **Defines a RAG bot**
   - `rag_bot(question)` retrieves relevant chunks, feeds them to `gpt-4o-mini` as context, and returns a short (max 3-sentence) answer along with the retrieved documents.
   - Instrumented with `@traceable` so runs are logged to LangSmith.
3. **Creates an evaluation dataset**
   - 25 hand-written question/answer pairs covering the three source topics (ReAct agents, prompt engineering, and prompt injection/adversarial attacks).
   - Uploaded to LangSmith as a dataset named `"RAG Test Evaluation"` via `client.create_dataset` and `client.create_examples`.
4. **Defines four evaluators (all LLM-as-judge, using `gpt-4o-mini` with structured output)**
   | Evaluator | Compares | Needs reference answer? | What it checks |
   |---|---|---|---|
   | `correctness` | RAG answer vs. ground-truth answer | Yes | Whether the answer is factually accurate and free of conflicting statements relative to the reference. |
   | `relevance` | RAG answer vs. question | No | Whether the answer is concise and actually addresses the question. |
   | `groundedness` | RAG answer vs. retrieved documents | No | Whether the answer is supported by the retrieved context, without hallucinating outside of it. |
   | `retrieval_relevance` | Retrieved documents vs. question | No | Whether the retrieved chunks contain content relevant to the question. |
   Each evaluator uses a `TypedDict` schema (e.g. `CorrectnessGrade`, `RelevanceGrade`, `GroundedGrade`, `RetrievalRelevanceGrade`) with an `explanation` and a boolean verdict, produced via `.with_structured_output(..., method="json_schema", strict=True)`.
5. **Runs the evaluation**
   - `client.evaluate(...)` runs `rag_bot` over every example in the dataset and scores each run with all four evaluators.
   - Results are tagged with an experiment prefix (`"rag-doc-relevance"`) and metadata noting the pipeline version, then converted to a pandas DataFrame for inspection (`experiment_results.to_pandas()`).
## Requirements
 
```bash
pip install langchain langchain-community langchain-openai langchain-text-splitters langsmith
```
 
## Environment variables
 
- `OPENAI_API_KEY` — used for embeddings (`OpenAIEmbeddings`) and chat models (`gpt-4o-mini`).
- `LANGSMITH_API_KEY` (and typically `LANGCHAIN_TRACING_V2=true`) — required for `@traceable`, dataset creation, and `client.evaluate`.
## Usage
 
Run the notebook top to bottom:
 
1. Build the vector store and retriever.
2. Sanity-check the retriever and `rag_bot` with a sample question.
3. Create the LangSmith dataset (only needs to be run once — re-running will attempt to create a duplicate dataset).
4. Define the four evaluators.
5. Run `client.evaluate(...)` to score the RAG bot across the dataset and view results in LangSmith or as a DataFrame.
## Notes
 
- The vector store is in-memory, so it's rebuilt from the source URLs each time the notebook runs — nothing is persisted.
- All grading is done by `gpt-4o-mini` at `temperature=0` for reproducibility.
- The dataset creation cell (`client.create_dataset`) is not idempotent; guard it (e.g. check for an existing dataset by name) if you plan to re-run the notebook end-to-end.
