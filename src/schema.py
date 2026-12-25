from pydantic import BaseModel, ConfigDict, Field
from typing import Literal


class RecipeChunk(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    TranslatedRecipeName: str
    TranslatedIngredients: str
    TotalTimeInMins: int
    Cuisine: str
    TranslatedInstructions: str
    URL: str
    Cleaned_Ingredients: str = Field(alias="Cleaned-Ingredients")
    Ingredient_count: int = Field(alias="Ingredient-count")
    embedding: list[float] = Field(default_factory=list)


class UserQuery(BaseModel):
    question: str = Field(..., min_length=3, description="The user's cooking question")


class RecipeAnswer(BaseModel):
    answer: str = Field(..., description="Step-by-step instructions")
    ingredients_needed: list[str] = Field(default_factory=list)
    source_titles: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)


class EvalLog(BaseModel):
    timestamp: str
    run_id: str
    id: str
    question: str = ""
    correct_answer: list[str] = Field(default_factory=list)
    output_answer: list[str] = Field(default_factory=list)
    recall: float | None = None
    precision: float | None = None
    average_precision: float | None = None
    reciprocal_rank: float | None = None
    hit: int | None = None
    expected_cuisine: list[str] = Field(default_factory=list)
    retrieved_cuisines: list[str] = Field(default_factory=list)
    cuisine_precision: float | None = None
    cuisine_hit: int | None = None
    cuisine_average_precision: float | None = None
    cuisine_reciprocal_rank: float | None = None
    retrieved_scores: list[float] = Field(default_factory=list)
    top_score: float | None = None
    k: int
    type: str
    filter_used: bool = False
    filters: dict | None = None
    params: dict | None = None
    version: str


class QueryFilter(BaseModel):
    query: str
    preparation_time_minutes: int | None = None
    preparation_time_criteria: Literal["less than", "more than", "exactly"] | None = None
    key_ingredients: list[str] = Field(default_factory=list)
    excluded_ingredients: list[str] = Field(default_factory=list)
    cuisine_type: str | None = None
