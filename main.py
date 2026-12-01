from query_wReranker import search

from llm_service import ask_llm


def main():

    while True:

        question = input("\nQuestion: ")

        if question.lower() == "exit":
            break

        results = search(question)

        contexts = results["documents"][0]

        answer = ask_llm(
            question,
            contexts,
        )

        print("\nAnswer\n")

        print(answer)


if __name__ == "__main__":
    main()