PATH_START_TOKEN = "<PATH>"
PATH_END_TOKEN = "</PATH>"
REL_SEP_TOKEN = " -> "
PATH_SEP_TOKEN = "<SEP>"

path_gen_prompt = """Reasoning path is a sequence of relations in the Knowledge Graph that connects the topic entity in the question to answer entities. Given a question, please generate a reasoning path in the Knowledge Graph starting from the topic entity to answer the question.
Question: {question}
Topic entity: {start_entity}"""

qa_path_sys_prompt = """You are a helpful and precise assistant for answering questions based on the provided reasoning paths on a knowledge graph. 
Please return all the possible answers from the entities mentioned in the reasoning paths. Please return each answer at a new line.
"""

qa_user_prompt_template = """Reasoning Paths:
{path_str}
Question: {question}
Answer:"""