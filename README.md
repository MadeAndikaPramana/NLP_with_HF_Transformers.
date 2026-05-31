# NLP with HuggingFace Transformers

Generative AI Guided Project on Cognitive Class by IBM

---

Name : Ida Bagus Made Andika Dwipramana

---

## My TODO

### 1. TODO 1 - Sentiment Analysis

```python
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
classifier("I have been working on a scholarship app to help high school students find opportunities they deserve.")
```

**Result:**

```
[{'label': 'NEGATIVE', 'score': 0.8397979854423523}]
```

**Analysis on TODO 1:**

The sentiment analysis model classified the sentence as NEGATIVE with a relatively high confidence score. This is an interesting result because the sentence itself has a positive intent. It suggests that the model may have associated words like "scholarship" and "opportunities" with pressure or hardship, rather than positivity. This highlights a limitation of general-purpose sentiment models when dealing with domain-specific or nuanced language.

---

### 2. TODO 2 - Topic Classification

```python
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
classifier(
    "The scholarship application requires academic transcripts, a motivation letter, and proof of financial need.",
    candidate_labels=["education", "finance", "sports", "technology"]
)
```

**Result:**

```
{'sequence': 'The scholarship application requires academic transcripts, a motivation letter, and proof of financial need.',
 'labels': ['education', 'finance', 'technology', 'sports'],
 'scores': [0.5242818593978882, 0.4302093386600854, 0.0296262731570005417, 0.015881456434726715]}
```

**Analysis on TODO 2:**

The zero-shot classifier correctly identifies "education" as the top label, followed closely by "finance". This makes sense since scholarship applications involve both academic and financial components. The model demonstrates its ability to handle multi-faceted topics without any task-specific training data.

---

### 3. TODO 3 - Text Generation

```python
generator = pipeline("text-generation", model="distilgpt2")
generator(
    "Artificial intelligence is transforming the way students access educational resources by",
    max_length=50,
    num_return_sequences=2,
)
```

**Result:**

```
[{'generated_text': 'Artificial intelligence is transforming the way students access educational resources by creating a personalized experience for teachers...'},
 {'generated_text': 'Artificial intelligence is transforming the way students access educational resources by creating higher-level learning experiences. These skills can be learned to use in real-world situations...'}]
```

**Analysis on TODO 3:**

The text generation model produces coherent and contextually relevant continuations of the prompt. Both outputs relate to personalized and practical learning, which aligns well with the theme of the input. This shows the model's ability to extend topic-specific prompts in a meaningful direction, though output quality can vary between runs.

---

### 3.5. TODO 3.5 - Fill Mask

```python
unmasker = pipeline("fill-mask", "distilroberta-base")
unmasker("Students who apply for scholarships need to demonstrate their <mask> and dedication.", top_k=4)
```

**Result:**

```
[{'score': 0.2562828063964844, 'token': 2720, 'token_str': ' commitment', 'sequence': 'Students who apply for scholarships need to demonstrate their commitment and dedication.'},
 {'score': 0.07697456330060959, 'token': 24299, 'token_str': ' grit', 'sequence': 'Students who apply for scholarships need to demonstrate their grit and dedication.'},
 {'score': 0.0653926655650389, 'token': 23210, 'token_str': ' professionalism', 'sequence': 'Students who apply for scholarships need to demonstrate their professionalism and dedication.'},
 {'score': 0.04998170584440231, 'token': 9699, 'token_str': ' courage', 'sequence': 'Students who apply for scholarships need to demonstrate their courage and dedication.'}]
```

**Analysis on TODO 3.5:**

The fill-mask model predicts contextually appropriate words for the masked token. "Commitment" ranks highest, which naturally pairs with "dedication" in the context of scholarship applications. The other predictions such as "grit" and "professionalism" are also relevant, demonstrating the model's understanding of formal and motivational language.

---

### 4. TODO 4 - Name Entity Recognition (NER)

```python
nlp = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")
example = "Andika studies at Infinite Learning in Bali and aims to apply for the LPDP scholarship."
ner_results = nlp(example)
print(ner_results)
```

**Result:**

```
[{'entity_group': 'PER', 'score': np.float32(0.9984392), 'word': 'Andika', 'start': 0, 'end': 6},
 {'entity_group': 'ORG', 'score': np.float32(0.9885951), 'word': 'Infinite Learning', 'start': 18, 'end': 35}]
```

**Analysis on TODO 4:**

The NER model successfully identifies "Andika" as a person and "Infinite Learning" as an organization, both with high confidence scores. The model correctly groups multi-word entities like "Infinite Learning" into a single entity span. This demonstrates the practical value of NER for extracting structured information from unstructured text.

---

### 5. TODO 5 - Question Answering

```python
question_answerer = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
question_answerer(
    question="What scholarship does Andika want to apply for?",
    context="Andika is a high school student in Indonesia who is preparing to apply for the LPDP scholarship. He has maintained a GPA of 3.8 and actively participates in community service.",
)
```

**Result:**

```
{'score': 0.7421773961286817, 'start': 79, 'end': 83, 'answer': 'LPDP'}
```

**Analysis on TODO 5:**

The question-answering model correctly extracts "LPDP" as the answer with a confidence score of 0.74. The model successfully locates the relevant span within the context and returns a concise, accurate answer. This shows the model's strong capability for extractive QA tasks even on domain-specific content.

---

### 6. TODO 6 - Text Summarization

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tokenizer = AutoTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")
model = AutoModelForSeq2SeqLM.from_pretrained("sshleifer/distilbart-cnn-12-6")

text_todo6 = """
Indonesia has one of the largest youth populations in the world, yet many talented students from
underprivileged backgrounds miss out on scholarship opportunities due to scattered information and
lack of guidance. CaBe, short for Cari Beasiswa, is a mobile application designed to bridge this
gap. By leveraging artificial intelligence, CaBe provides personalized scholarship recommendations,
readiness scoring, and step-by-step application guidance to help high school students navigate the
complex landscape of scholarship programs in Indonesia.
"""

inputs = tokenizer(text_todo6, return_tensors="pt", max_length=1024, truncation=True)
summary_ids = model.generate(inputs["input_ids"], max_length=59, min_length=20, do_sample=False)
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
print(summary)
```

**Result:**

```
CaBe, short for Cari Beasiswa, is a mobile application designed to bridge this gap . By leveraging artificial intelligence, CaBe provides personalized scholarship recommendations and step-by-step applicat...
```

**Analysis on TODO 6:**

The summarization model condenses the paragraph into a shorter version that retains the core message about CaBe and its AI-powered features. The output closely follows the original sentence structure, which is characteristic of extractive-style summarization. The result is coherent and readable, suitable for quick overviews.

---

### 7. TODO 7 - Translation (Indonesian to French)

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tokenizer_id_fr = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-id-fr")
model_id_fr = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-id-fr")

kalimat = "Beasiswa membantu siswa meraih impian mereka meskipun memiliki keterbatasan finansial."
inputs = tokenizer_id_fr(kalimat, return_tensors="pt")
translated = model_id_fr.generate(**inputs, max_length=50)
print(tokenizer_id_fr.decode(translated[0], skip_special_tokens=True))
```

**Result:**

```
Les études aident les élèves à réaliser leurs rêves malgré leurs limites financières.
```

**Analysis on TODO 7:**

The translation model accurately translates the Indonesian sentence into natural French. The output is grammatically correct and maintains the original meaning. Using the `Helsinki-NLP/opus-mt-id-fr` model directly supports Indonesian to French translation without requiring an intermediate step through English.

---

## Analysis on this project

This project provides hands-on exposure to seven core NLP tasks using HuggingFace Transformers. Through each task, it becomes clear that the `pipeline()` API is a powerful abstraction that makes state-of-the-art models accessible with minimal code. However, newer versions of the library may not support all pipeline task strings — in those cases, loading models manually via `AutoTokenizer` and `AutoModelForSeq2SeqLM` is a reliable alternative. Each task demonstrated unique strengths: sentiment analysis excels at polarity detection, zero-shot classification removes the need for labeled training data, NER extracts structured information from raw text, and translation models handle cross-lingual tasks with high accuracy. Overall, HuggingFace Transformers significantly lowers the barrier to applying NLP in real-world applications.
