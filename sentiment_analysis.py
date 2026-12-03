import dotenv
import os
from openai import OpenAI
from transformers import pipeline

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        self.classifier = pipeline("zero-shot-classification",
                                   model="typeform/distilbert-base-uncased-mnli")

        self.messages = [{
            'role': 'system',
            'content': 'Classify the sentiment of the text as positive, negative and neutral.'
        }]

    def sentiment_analysis(self, text):
        labels = ['Positive', 'Negative', 'Neutral']
        result = self.classifier(text, candidate_labels=labels)

        print(result)


def main():
    analyzer = Analyzer()
    analyzer.sentiment_analysis("this product is perfect")


if __name__ == '__main__':
    main()
