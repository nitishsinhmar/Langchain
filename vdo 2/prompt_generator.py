
from langchain_core.prompts import PromptTemplate

# Research Paper Summary Template
template = PromptTemplate(
    template="""
Please summarize the research paper titled "{paper_input}".

Follow these specifications:

Explanation Style: {style_input}
Explanation Length: {length_input}

1. Mathematical Details:
   - Include relevant mathematical equations if present.
   - Explain mathematical concepts in simple language.
   - Provide code snippets wherever applicable.

2. Analogies:
   - Use relatable real-world analogies to explain complex concepts.

3. Key Concepts:
   - Explain the main objectives of the research paper.
   - Describe the methodology used.
   - Highlight important findings and conclusions.

4. Accuracy:
   - Do not generate false or unsupported information.
   - If information is unavailable, respond with:
     "Insufficient information available."

Ensure the explanation is clear, accurate, and follows the requested style and length.
""",
    input_variables=[
        'paper_input',
        'style_input',
        'length_input'
    ],
    validate_template=True
)

# Save template
template.save('template.json')
