from transformers import AutoModel, AutoTokenizer
m = "sentence-transformers/all-mpnet-base-v2"; AutoModel.from_pretrained(m); AutoTokenizer.from_pretrained(m); print("mpnet ok")
