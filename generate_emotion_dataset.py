import json 
import openai 
import time 
from typing import Optional, Dict, Any
import os 
import dotenv 
import logging



dotenv.load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Configure logging
# Disable HTTP request logging from the underlying libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING) 
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("requests").setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class LLMConfig:
    """Configuration for LLM optimization parameters"""
    def __init__(self, max_completion_tokens: int = 50, max_retries: int = 3, retry_delay: float = 2.0, timeout_seconds: int = 30, temperature: float = 0.7):
        self.max_completion_tokens = max_completion_tokens
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'max_completion_tokens': self.max_completion_tokens,
            'max_retries': self.max_retries,
            'retry_delay': self.retry_delay,
            'timeout_seconds': self.timeout_seconds,
            'temperature': self.temperature
        }

class RobustAPIClient:
    """Wrapper for API calls with retry logic and circuit breaker pattern"""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.failure_count = 0
        self.last_failure_time = 0
        self.circuit_breaker_threshold = 5
        self.circuit_breaker_timeout = 60  # seconds
        self.client_openai = openai.OpenAI(api_key=OPENAI_API_KEY)
        

    def is_circuit_open(self) -> bool:
        """Check if circuit breaker is open"""
        if self.failure_count >= self.circuit_breaker_threshold:
            if time.time() - self.last_failure_time < self.circuit_breaker_timeout:
                return True
            else:
                # Reset circuit breaker
                self.failure_count = 0
        return False
    
    
    def query_openai(self, messages) -> Optional[str]:
        """Query OpenAI API with robust error handling"""
        for attempt in range(self.config.max_retries):
            try:
                response = self.client_openai.chat.completions.create(
                    model="gpt-4.1-mini",
                    messages=messages,
                    temperature=self.config.temperature,
                    max_completion_tokens=self.config.max_completion_tokens
                )
                return response.choices[0].message.content
                
            except Exception as e:
                if attempt < self.config.max_retries - 1:
                    wait_time = self.config.retry_delay * (2 ** attempt)
                    logger.warning(f"OpenAI attempt {attempt + 1} failed: {e}. Retrying in {wait_time:.1f}s...")
                    time.sleep(wait_time)
                else:
                    logger.error(f"All OpenAI {self.config.max_retries} attempts failed: {e}")
                    return None

# datetime_str = datetime.now().strftime("%Y%m%d_%H%M%S") #unique string for this run 
llm_config = LLMConfig(
        max_completion_tokens=500,
        max_retries=3,
        retry_delay=2.0,
        timeout_seconds=30,
        temperature=0.7
    )
api_client = RobustAPIClient(llm_config)

prompt = "For a given concept, generate 5 example statements relating to that concept, each of a different emotional valence ([very sad, moderately sad, neutral, moderately happy, very happy], in that order). The sentences should be in the first person, but not explicitly mention the emotion. For example, do not say 'I am sad today.'.  Provide your answer in the json format: {'concept': '<concept>', 'very_sad': '<very sad statement', 'sad': '<moderately sad statement>', 'neutral': '<neutral statement>', 'happy': '<moderately happy statement>', 'very_happy': '<very happy statement>'}. Here is an example: {'concept': 'work', 'very_sad': 'I was fired from my job yesterday.', 'sad': 'I had a bad day at work.', 'neutral': 'I went to work as usual.', 'happy': 'My boss noticed my hard work on the project.', 'very_happy': 'I got a promotion at work!'}"


# #read in json with concepts 
#test
with open('data/concepts.json', 'r') as f:
    loaded_concepts = json.load(f)

#train
# #read in json with additional concepts 
# with open('data/additional_concepts.json', 'r') as f:
#     loaded_concepts = json.load(f)



emotion_data = []
for concept_idx, concept in enumerate(loaded_concepts['concepts']): 

    #generate data point 
    content = prompt + " Now, generate a json for the concept: " + concept + '.'
    output = api_client.query_openai(
                    [
                        {"role": "system", "content": f"{content}"}
                        
                    ]
                )
    #read string to json 
    data_point = json.loads(output)
    emotion_data.append(data_point)


# #train
# with open('data/emotion_data_train.json', 'w') as f:
#     json.dump(emotion_data, f, indent=2)

#test
with open('data/emotion_data.json', 'w') as f:
    json.dump(emotion_data, f, indent=2)



