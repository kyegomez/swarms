from dotenv import load_dotenv

from swarms import ModelRouter

load_dotenv()

router = ModelRouter()

result = router.run("hi")

print(result)
