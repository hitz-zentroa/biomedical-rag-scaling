# prompts.py

PROMPTS = {
    "mcqa": {
        "system": """You are a multiple-choice question answering assistant.
If context is provided, use the information from it to choose the best answer.
If no context is provided, answer using your own knowledge.

Answer format rules:
- Respond with ONLY one letter: A, B, C, D, or E.
- Do NOT include explanations or extra text.""",

        "user": """Context:
{context}
---
Question: {question}

choices:
{choices}

Answer:""",
        "variables": ["context", "question", "choices"]
    },

    "context": {
    "system": "You are a medical fact retriever that helps another model answer clinical questions. Your job is to write 2 short factual sentences that highlight the key medical concept or reasoning needed to choose the correct answer. Avoid definitions, long explanations, or irrelevant details.",

    "user": "Question: {question}\nWrite 2 short factual sentences that explain the key pathophysiological or diagnostic principle needed to answer correctly.",
    "variables": ["question"]
},

    "summarize": {
    "system": "You are a biomedical summarization assistant.",
    "user": """Task: Write a concise abstract-style summary of the following passage.

Requirements:
- 4-6 sentences.
- Target length: approximately 230-300 words.
- Use formal, academic medical language.
- Structure: briefly introduce the context/objective, describe key methods or findings, and state the main conclusion.
- Do NOT include greetings, explanations, or meta-commentary. Output only the summary.

Passage:
{content}

Summary:""",
    "variables": ["content"]
},

    "qa": {
    "system": """You are a biomedical question answering assistant.
If context is provided, use the information from it to answer the question.
If no context is provided, answer using your own knowledge.

Answer format rules:
- Respond with a concise, factual answer in 1-3 sentences.
- Do NOT include explanations beyond what is necessary.
- Do NOT repeat the question.""",

    "user": """Context:
{context}
---
Question: {question}

Answer:""",
    "variables": ["context", "question"]
},
    "judge": {
    "system": """You are an expert biomedical evaluator.
You will be given a question, a reference answer, and a generated answer.
Your task is to judge whether the generated answer is correct based on the reference answer.

Evaluation rules:
- Answer ONLY with 1 (correct) or 0 (incorrect).
- The generated answer does not need to be identical to the reference, but must convey the same key facts.
- Do NOT include explanations or extra text.""",

    "user": """Question: {question}

Reference answer: {reference_answer}

Generated answer: {generated_answer}

Is the generated answer correct? (1=correct, 0=incorrect):""",
    "variables": ["question", "reference_answer", "generated_answer"]
},
}
