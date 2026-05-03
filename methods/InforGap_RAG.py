from model.custom_language_model import LlamaLLM
from methods.Tools import Tools
from typing import List, Dict, Any
from utils import prompt
from utils.prompt import Prompt
import re
from utils.parse import parse_final_answer
class InforGap_RAG:
    def __init__(self, model):
        self.model = model
        self.name = "InforGap_RAG"
        self.max_steps = 3
        self.tools = Tools()
        self.prompt = Prompt()
        

    @staticmethod
    def run_history(run_history: Dict[str, Any], step: int, new_information = None, missing_info = None, targeted_queries = None, retrieved_chunks = None) -> Dict[str, Any]:
        run_history[f"step_{step+1}"] = {
                "new_information": new_information if new_information else [],
                "missing_info": missing_info if missing_info else [],
                "targeted_queries": targeted_queries if targeted_queries else [],
                "retrieved_chunks": retrieved_chunks if retrieved_chunks else []
            }
        return run_history

    @staticmethod
    def extract_brackets(text):
        return re.findall(r'\[(.*?)\]', text)

    def extract_known_information(self, question, context) -> List[str]:
        prompt_text = self.prompt.extract_known_information_prompt(question, context)
        known_text = self.model.generate(prompt_text)['response']
        known_info = InforGap_RAG.extract_brackets(known_text)
        return known_info

    def detect_missing_information(self, question, context) -> List[str]:
        prompt_text = self.prompt.detect_missing_information_prompt(question, context)
        missing_text = self.model.generate(prompt_text)['response']
        missing_info = InforGap_RAG.extract_brackets(missing_text)
        return missing_info

    

    def check_answerability(self, question, known_information, threshold=0.5) -> bool:
        prompt_text = self.prompt.check_answerability_prompt(question, known_information)
        answerability_text = self.model.generate(prompt_text, use_confident=True)
        lable = answerability_text.get("label", "")
        confidence = answerability_text.get("confidence", 0.0)
        if lable == "YES" and confidence >= threshold:
            return True
        else:
            return False

    def targeted_retrieval(self, query) -> List[str]:
        return self.tools.retriever(query, top_k=5)

    def inference(self, question: str, qid: str) -> Dict:

        self.tools.set_qid(qid)
        known_information = []
        run_history = {}
        first_chunk = self.targeted_retrieval(question)

        for step in range(self.max_steps):

            new_information = self.extract_known_information(question, first_chunk)

            if not any(x.lower().strip() == 'none' for x in new_information):
                known_information.extend(new_information)

            missing_info = self.detect_missing_information(question, known_information)

            if all(x.lower().strip() == 'none' for x in missing_info):
                if self.check_answerability(question, known_information):
                    run_history = self.run_history(run_history, step, new_information, missing_info)
                    break
    
            first_chunk = []
            for query in missing_info:
                retrieved_chunks = self.targeted_retrieval(query)
                first_chunk.append(retrieved_chunks)

            run_history = self.run_history(run_history, step, new_information, missing_info, missing_info, first_chunk)
        
        # Final answer generation using the model
        generate_answer_prompt = self.prompt.generate_answer_prompt(question, known_information)
        final_answer = self.model.generate(generate_answer_prompt)['response']
        final_answer = parse_final_answer(final_answer)
        run_history[f"step_{len(run_history)+1}"] = {
            "known_information": known_information,
            "Final": final_answer
        }
        return run_history
