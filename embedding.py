import dotenv
from sentence_transformers import SentenceTransformer, util

dotenv.load_dotenv()

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def find_closest(query, sentences):
    embeddings = model.encode(sentences)
    query_embeddings = model.encode(query)

    closet_index = 0
    closet_score = -1

    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_embeddings).item()
        if similarity > closet_score:
            closet_index = index
            closet_score = similarity

    return sentences[closet_index]


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]
    query = 'to day is happy'

    embeddings = model.encode(sentences)
    query_embeddings = model.encode(query)

    print(util.semantic_search(query_embeddings, embeddings, top_k=2))


if __name__ == '__main__':
    main()
