from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
from typing import Optional, Literal
from pydantic import BaseModel, Field

load_dotenv()

# Hugging Face model
model = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    max_new_tokens=1024,
    do_sample=False
)

# Schema
class Review(BaseModel):

    key_themes: list[str] = Field(
        description="Write down all key themes discussed in the review"
    )

    summary: str = Field(
        description="A brief summary of the review"
    )

    sentiment: Literal["pos", "neg", "neutral"] = Field(
        description="Overall sentiment of the review"
    )

    pros: Optional[list[str]] = Field(
        default=None,
        description="List all the pros"
    )

    cons: Optional[list[str]] = Field(
        default=None,
        description="List all the cons"
    )

    name: Optional[str] = Field(
        default=None,
        description="Name of the reviewer"
    )


# Structured output parser
parser = PydanticOutputParser(pydantic_object=Review)

# Prompt template
prompt = PromptTemplate(
    template="""
    You are an expert review analysis system.

    Analyze the following review and extract the information.
    Return only valid JSON. Do not include markdown.

    Review:
    {review}

    {format_instructions}
    """,
    input_variables=["review"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)

# LangChain pipeline
structured_model = prompt | model | parser

# Input review
review_text = """
I recently upgraded to the Samsung Galaxy S24 Ultra,
and I must say, it's an absolute powerhouse!

The Snapdragon 8 Gen 3 processor makes everything
lightning fast, whether I'm gaming, multitasking,
or editing photos.

The 5000mAh battery easily lasts a full day even
with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking
and quick sketches, though I don't use it often.

The 200MP camera is amazing. Night mode captures
crisp, vibrant images even in low light.
Zooming up to 100x works well for distant objects,
but anything beyond 30x loses quality.

However, the weight and size make it uncomfortable
for one-handed use. Samsung's One UI comes with
too much bloatware.

The $1,300 price tag is also expensive.

Pros:
Powerful processor
Stunning camera
Long battery life
Fast charging
S-Pen support

Review by Nitish Singh
"""

# Invoke model
result = structured_model.invoke({
    "review": review_text
})

# Print structured output
print(result)