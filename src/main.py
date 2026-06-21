from query import query_rag_pipeline


def main():

    print("Document Q&A Bot")
    print("Type 'exit' to quit")

    while True:

        question = input("\nAsk Question: ")

        if question.lower() == "exit":
            break

        answer = query_rag_pipeline(question)

        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()
