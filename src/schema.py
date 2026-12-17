from pydantic import BaseModel, ConfigDict, Field

class RecipeChunk(BaseModel):
    model_config = ConfigDict(populate_by_name=True)  # accept field name OR alias

    TranslatedRecipeName: str
    TranslatedIngredients: str
    TotalTimeInMins: int
    Cuisine: str
    TranslatedInstructions: str
    URL: str
    Cleaned_Ingredients: str = Field(alias = 'Cleaned-Ingredients')
    # image_url: str = Field(alias = 'image-url')
    Ingredient_count: int = Field(alias = 'Ingredient-count')
    embedding: list[float] = Field(default_factory=list)

class UserQuery(BaseModel):
    question: str = Field(..., min_length=3, description="The user's cooking question")

class RecipeAnswer(BaseModel):
    answer: str = Field(...,description = "Step-by-step instructions")
    ingredients_needed: list[str] = Field(default_factory=list)
    source_titles: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)

  
    
