class Prompt:
    def __init__(self):
        self.name = "Prompt"
    
    def extract_known_information_prompt(self, question, context):
        return f"""
You are an information extraction system.

Your task is to extract ONLY the key facts from the context that are useful for answering the question.

Question:
{question}

Context:
{context}

Rules:
- Extract only relevant facts.
- Do NOT answer the question.
- Do NOT include explanations.
- Each fact must be short, atomic, and self-contained.
- Each fact MUST be enclosed in square brackets [].
- Do NOT output anything outside of the brackets.
- If no relevant information is found, output: [NONE]

Output format:
[Fact 1]
[Fact 2]
[Fact 3]
"""
        
    def detect_missing_information_prompt(self, question, known_information):
        return f"""
You are an information gap detection system.

Your task is to identify what important information is MISSING in order to answer the question.

Question:
{question}

Known Information:
{known_information}

Rules:
- Analyze the question and the known information carefully.
- Identify what key facts are still missing.
- Do NOT answer the question.
- Do NOT repeat known information.
- Each missing item must be concise, atomic, and necessary.
- Each item MUST be enclosed in square brackets [].
- Do NOT output anything outside of the brackets.

Important:
- If the known information is empty, irrelevant, or [NONE], you MUST generate missing information.
- In this case, infer what information is required directly from the question.
- ONLY output [NONE] if the known information is already sufficient to fully answer the question.

Output format:
[Missing Fact 1]
[Missing Fact 2]
[Missing Fact 3]
"""
    
    def check_answerability_prompt(self, question, known_information):
        return f"""
You are a verification system for question answering.

Your task is to determine whether the given known information is sufficient to answer the question completely and correctly.

Question:
{question}

Known Information:
{known_information}

Instructions:
- Carefully analyze the question and the known information.
- Determine whether ALL necessary information is present.
- The answer must be fully supported by the known information.
- Do NOT rely on external knowledge.
- Be strict: if any important detail is missing, answer NO.

Output format:
Answer with exactly one word: YES or NO.
Do not output anything else.
"""
    
    def generate_answer_prompt(self, question, known_information):
        return f"""
You are an expert reasoning system.

Question:
{question}

Known Information:
{known_information}

Step 1: Identify which facts are relevant.
Step 2: Combine them logically to form an answer.

Rules:
- ONLY use the provided facts.
- Do NOT add new information.
- Keep the answer precise and minimal.
- output short answer without explanations.

Output format:
Final Answer: <final answer>
"""