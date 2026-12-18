from transformers import AutoModelForCausalLM, AutoTokenizer
m = "Qwen/Qwen2.5-0.5B-Instruct"; AutoModelForCausalLM.from_pretrained(m); AutoTokenizer.from_pretrained(m); print("qwen ok")
