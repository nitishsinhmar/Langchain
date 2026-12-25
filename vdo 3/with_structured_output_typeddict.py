from langchain_huggingface import (
    HuggingFaceEndpoint,
    ChatHuggingFace
)
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal

load_dotenv()

# Hugging Face LLM
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-72B-Instruct",
    task="conversational",
    max_new_tokens=1024,
    do_sample=False
)

model = ChatHuggingFace(llm=llm)

# Schema
class Review(TypedDict):

    key_themes: Annotated[
        list[str],
        "Write down all key themes discussed in the review"
    ]

    summary: Annotated[
        str,
        "A brief summary of the review"
    ]

    sentiment: Annotated[
        Literal["pos", "neg", "neutral"],
        "Return the overall sentiment of the review"
    ]

    pros: Annotated[
        Optional[list[str]],
        "Write down all the pros inside a list"
    ]

    cons: Annotated[
        Optional[list[str]],
        "Write down all the cons inside a list"
    ]

    name: Annotated[
        Optional[str],
        "Write the name of the reviewer"
    ]


# Structured output
structured_model = model.with_structured_output(Review)

# Input review
result = structured_model.invoke("""
I recently upgraded to the Samsung Galaxy S24 Ultra,
and I must say, it's an absolute powerhouse!

The Snapdragon 8 Gen 3 processor makes everything
lightning fast, whether I'm gaming, multitasking,
or editing photos.

The 5000mAh battery easily lasts a full day even
with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking
and quick sketches.

The 200MP camera is amazing. Night mode captures
crisp, vibrant images even in low light.
However, anything beyond 30x zoom loses quality.

The weight and size make it uncomfortable for
one-handed use. Samsung's One UI comes with
too much bloatware. The $1,300 price tag is expensive.

Pros:
Powerful processor
Stunning camera
Long battery life with fast charging
S-Pen support

Review by Nitish Singh
""")

print(result["name"])