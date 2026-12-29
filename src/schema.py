from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Literal


class RecipeChunk(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    TranslatedRecipeName: str
    TranslatedIngredients: str
    TotalTimeInMins: int
    Cuisine: str
    TranslatedInstructions: str
    URL: str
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


class AliasFilter(BaseModel):
    # v10: every ingredient and cuisine is a group, the user's word first, then its aliases
    query: str
    preparation_time_minutes: int | None = None
    preparation_time_criteria: Literal["less than", "more than", "exactly"] | None = None
    key_ingredients: list[list[str]] = Field(default_factory=list)
    excluded_ingredients: list[list[str]] = Field(default_factory=list)
    cuisine_type: list[str] = Field(default_factory=list)
    excluded_cuisines: list[str] = Field(default_factory=list)

    @field_validator("key_ingredients", "excluded_ingredients")
    @classmethod
    def drop_empty_words(cls, groups):
        # the LLM sometimes adds "" to a group, and "" would match every recipe
        groups = [[word for word in group if word.strip()] for group in groups]
        return [group for group in groups if group]

    @field_validator("cuisine_type", "excluded_cuisines")
    @classmethod
    def drop_empty_cuisines(cls, words):
        return [word for word in words if word.strip()]
