import os
from typing import Any
from dotenv import load_dotenv

os.environ["GIT_PYTHON_REFRESH"] = "quiet"

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper


load_dotenv()


LLM_MODEL = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-3-small"


QA_PAIRS = [
    (
        "What does sustainable development mean?",
        "Development that meets today's needs without preventing future generations from meeting their own needs",
    ),
    (
        "What are the three pillars of sustainable development?",
        "Economic growth, social inclusion, and environmental protection",
    ),
    (
        "How many global goals did countries agree on in the 2030 Agenda?",
        "17 Sustainable Development Goals",
    ),
    (
        "What is the Paris Agreement's temperature target?",
        "Limit global warming to 1.5 degrees Celsius above pre-industrial levels",
    ),
    (
        "What does a circular economy try to reduce?",
        "Waste, by keeping products and materials in use for as long as possible",
    ),
    (
        "What are two examples of circular economy actions?",
        "Recycling and repairing products instead of throwing them away",
    ),
    (
        "What basic needs are highlighted under social equity?",
        "Access to clean water, basic education, and healthcare for all people",
    ),
    (
        "What role do individuals play in sustainable development?",
        "Individuals can reduce waste, save energy, and make eco-friendly choices",
    ),
    (
        "Why is limiting global warming to 1.5 degrees Celsius important?",
        "Beyond 1.5 degrees Celsius, risks of floods, droughts, and extreme weather increase significantly",
    ),
    (
        "What is the target year for the Sustainable Development Goals?",
        "2030",
    ),
]


def run_evaluation(chain, retriever):
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError(
            "OPENAI_API_KEY was not found in the .env file."
        )

    langchain_llm = ChatOpenAI(
    model=LLM_MODEL
    )

    langchain_embeddings = OpenAIEmbeddings(
    model=EMBED_MODEL
    )

    evaluator_llm = LangchainLLMWrapper(
    langchain_llm
    )

    evaluator_embeddings = LangchainEmbeddingsWrapper(
    langchain_embeddings
    ) 

    dataset: list[dict[str, Any]] = []

    for i, (question, ground_truth) in enumerate(
        QA_PAIRS,
        start=1
    ):
        print(f"Preparing question {i}/{len(QA_PAIRS)}")

        context_docs = retriever.invoke(question)

        contexts = [
            doc.page_content
            for doc in context_docs
        ]

        context_str = "\n\n".join(contexts)

        result = chain.invoke({
            "context": context_str,
            "question": question
        })

        dataset.append({
            "user_input": question,
            "retrieved_contexts": contexts,
            "response": result.content,
            "reference": ground_truth,
        })

    evaluation_dataset = EvaluationDataset.from_list(dataset)

    results = evaluate(
        dataset=evaluation_dataset,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        raise_exceptions=True
    )

    df = results.to_pandas()

    df.to_csv(
        "evaluation_results.csv",
        index=False
    )

    print(df)

    return df