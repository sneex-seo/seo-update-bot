import os
import sys
import tempfile

# state.json і bot.log тестів - у тимчасовій папці, без токена Telegram і ключа OpenAI
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="seo-update-bot-test-")
os.environ["TELEGRAM_BOT_TOKEN"] = ""
os.environ["OPENAI_API_KEY"] = ""
os.environ["AI_ANALYSIS"] = "off"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
