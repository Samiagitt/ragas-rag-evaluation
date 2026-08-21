from dotenv import load_dotenv

load_dotenv()

from rag_pipeline import rag_chain
from evaluate import run_evaluation


def main():
    print("Building RAG pipeline...")
    chain, retriever = rag_chain()
    print("Pipeline ready. Running evaluation...\n")
    run_evaluation(chain, retriever)
    
    evaluation_df = run_evaluation(
    chain=chain,
    retriever=retriever
)

if __name__ == "__main__":
    main()