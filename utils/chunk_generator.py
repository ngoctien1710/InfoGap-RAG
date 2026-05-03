from data.hotpot_loader import load_hotpotqa_qa
import json
import os
import nltk

nltk.download("punkt")
from nltk.tokenize import sent_tokenize


def build_sentences_with_title(context):
    """
    Convert HotpotQA context into:
    list of sentences, each sentence contains its title
    """

    sentences_with_title = []

    for title, sentences in context:
        title = title.strip()

        for sent in sentences:
            sent = sent.strip()

            # attach title to every sentence (your idea)
            formatted = f"[TITLE] {title} [SENT] {sent}"
            sentences_with_title.append(formatted)

    return sentences_with_title


def sentence_chunking(sentences, max_sentences=3, overlap=1):
    """
    Sliding window over sentences
    """

    chunks = []
    i = 0

    while i < len(sentences):
        chunk = sentences[i:i + max_sentences]
        chunk_text = " ".join(chunk)

        chunks.append(chunk_text)

        i += (max_sentences - overlap)

    return chunks


def generate_chunks(data_map, output_dir="chunks"):
    os.makedirs(output_dir, exist_ok=True)

    for qid, qa in data_map.items():

        context = qa["context"]

        # 1. each sentence carries its title
        sentences = build_sentences_with_title(context)

        # 2. chunking
        chunks = sentence_chunking(
            sentences,
            max_sentences=3,
            overlap=1
        )

        # 3. save ONLY chunks
        file_path = os.path.join(output_dir, f"{qid}.json")

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    data_map = load_hotpotqa_qa()
    generate_chunks(data_map)