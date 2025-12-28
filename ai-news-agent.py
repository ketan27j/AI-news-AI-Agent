import os
from typing import TypedDict, Annotated, List, Dict
from datetime import datetime, timedelta
import operator

from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

# News fetching imports
try:
    from newsapi import NewsApiClient
    import feedparser
    import requests
    from bs4 import BeautifulSoup
    from telegram import Bot
    from telegram.error import TelegramError
    import asyncio
except ImportError:
    print("Installing required packages...")
    os.system("pip install newsapi-python feedparser requests beautifulsoup4 python-telegram-bot")
    from newsapi import NewsApiClient
    import feedparser
    import requests
    from bs4 import BeautifulSoup
    from telegram import Bot
    from telegram.error import TelegramError
    import asyncio


# ==================== STATE DEFINITION ====================
class AgentState(TypedDict):
    """State that flows through the agent"""
    news_articles: Annotated[List[Dict], operator.add]
    selected_trend: str
    draft_post: str
    final_post: str
    iteration: int
    feedback: str
    telegram_sent: bool
    telegram_response: str


# ==================== NEWS FETCHING FUNCTIONS ====================
class NewsAggregator:
    """Aggregates AI news from multiple sources"""
    
    def __init__(self, newsapi_key: str = None):
        self.newsapi_key = newsapi_key
        if newsapi_key:
            self.newsapi = NewsApiClient(api_key=newsapi_key)
    
    def fetch_newsapi(self, query: str = "artificial intelligence", days: int = 3) -> List[Dict]:
        """Fetch from NewsAPI (requires free API key)"""
        if not self.newsapi_key:
            return []
        
        try:
            from_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
            response = self.newsapi.get_everything(
                q=query,
                from_param=from_date,
                language='en',
                sort_by='publishedAt',
                page_size=10
            )
            
            return [{
                'title': article['title'],
                'description': article['description'],
                'url': article['url'],
                'published': article['publishedAt'],
                'source': article['source']['name']
            } for article in response.get('articles', [])]
        except Exception as e:
            print(f"NewsAPI error: {e}")
            return []
    
    def fetch_rss_feeds(self) -> List[Dict]:
        """Fetch from AI-focused RSS feeds (no API key needed)"""
        feeds = [
            'https://techcrunch.com/category/artificial-intelligence/feed/',
            'https://www.artificialintelligence-news.com/feed/',
            'https://feeds.feedburner.com/venturebeat/SZYF',  # VentureBeat AI
        ]
        
        articles = []
        for feed_url in feeds:
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:5]:
                    articles.append({
                        'title': entry.get('title', ''),
                        'description': entry.get('summary', '')[:300],
                        'url': entry.get('link', ''),
                        'published': entry.get('published', ''),
                        'source': feed.feed.get('title', 'RSS Feed')
                    })
            except Exception as e:
                print(f"RSS feed error for {feed_url}: {e}")
        
        return articles
    
    def fetch_hackernews_ai(self) -> List[Dict]:
        """Fetch AI-related posts from Hacker News API (no key needed)"""
        try:
            response = requests.get('https://hacker-news.firebaseio.com/v0/topstories.json')
            story_ids = response.json()[:30]
            
            articles = []
            for story_id in story_ids:
                story_response = requests.get(f'https://hacker-news.firebaseio.com/v0/item/{story_id}.json')
                story = story_response.json()
                
                title = story.get('title', '').lower()
                if any(keyword in title for keyword in ['ai', 'llm', 'gpt', 'machine learning', 'neural', 'anthropic', 'openai']):
                    articles.append({
                        'title': story.get('title', ''),
                        'description': story.get('text', '')[:300] if story.get('text') else '',
                        'url': story.get('url', f"https://news.ycombinator.com/item?id={story_id}"),
                        'published': datetime.fromtimestamp(story.get('time', 0)).isoformat(),
                        'source': 'Hacker News'
                    })
                    
                if len(articles) >= 10:
                    break
                    
            return articles
        except Exception as e:
            print(f"Hacker News error: {e}")
            return []
    
    def get_all_news(self) -> List[Dict]:
        """Aggregate news from all sources"""
        all_articles = []
        
        # Fetch from all sources
        all_articles.extend(self.fetch_rss_feeds())
        all_articles.extend(self.fetch_hackernews_ai())
        
        if self.newsapi_key:
            all_articles.extend(self.fetch_newsapi())
        
        # Remove duplicates and sort by date
        seen_titles = set()
        unique_articles = []
        for article in all_articles:
            if article['title'] not in seen_titles:
                seen_titles.add(article['title'])
                unique_articles.append(article)
        
        return unique_articles[:15]  # Return top 15


# ==================== AGENT NODES ====================
def fetch_news_node(state: AgentState) -> AgentState:
    """Node 1: Fetch latest AI news"""
    print("\n📰 Fetching latest AI news...")
    
    newsapi_key = os.getenv('NEWSAPI_KEY')  # Optional
    aggregator = NewsAggregator(newsapi_key)
    articles = aggregator.get_all_news()
    
    print(f"✓ Found {len(articles)} articles")
    return {"news_articles": articles, "iteration": 0}


def analyze_trends_node(state: AgentState) -> AgentState:
    """Node 2: Analyze news and select most interesting trend"""
    print("\n🔍 Analyzing trends...")
    
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.7)
    
    # Format articles for analysis
    articles_text = "\n\n".join([
        f"Article {i+1}:\nTitle: {a['title']}\nSource: {a['source']}\nDescription: {a['description']}"
        for i, a in enumerate(state['news_articles'][:10])
    ])
    
    messages = [
        SystemMessage(content="""You are an AI trend analyst specializing in identifying 
        newsworthy developments in artificial intelligence. Analyze the provided articles 
        and identify the single most interesting, impactful, or trending topic that would 
        make for an engaging LinkedIn post."""),
        HumanMessage(content=f"""Here are recent AI news articles:

{articles_text}

Identify the most compelling trend or news item. Consider:
- Recency and novelty
- Business impact
- Technical significance
- Audience engagement potential

Respond with a brief summary (2-3 sentences) of the selected trend and why it matters.""")
    ]
    
    response = llm.invoke(messages)
    selected_trend = response.content
    
    print(f"✓ Selected trend: {selected_trend[:100]}...")
    return {"selected_trend": selected_trend}


def generate_post_node(state: AgentState) -> AgentState:
    """Node 3: Generate LinkedIn post"""
    print("\n✍️ Generating LinkedIn post...")
    
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.8)
    
    messages = [
        SystemMessage(content="""You are an expert LinkedIn content creator specializing in AI/tech content.
        
Create engaging LinkedIn posts that:
- Start with a hook that grabs attention
- Are conversational and authentic
- Use 2-3 short paragraphs (not walls of text)
- Include relevant insights or implications
- End with a thought-provoking question or call-to-action
- Use 3-5 relevant hashtags
- Are 150-250 words
- Avoid excessive emojis (use sparingly, 1-2 max)

Write in a professional yet approachable tone."""),
        HumanMessage(content=f"""Based on this AI trend, create an engaging LinkedIn post:

{state['selected_trend']}

Additional context from articles:
{state['news_articles'][0]['title']}
{state['news_articles'][0]['description']}""")
    ]
    
    response = llm.invoke(messages)
    draft_post = response.content
    
    print(f"✓ Generated draft post ({len(draft_post)} chars)")
    return {"draft_post": draft_post}


def review_post_node(state: AgentState) -> AgentState:
    """Node 4: Review and refine the post"""
    print("\n📝 Reviewing post...")
    
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.3)
    
    messages = [
        SystemMessage(content="""You are a content editor reviewing LinkedIn posts. 
        Evaluate the post for:
        - Engagement potential (hook, readability)
        - Clarity and structure
        - Professional tone
        - Appropriate length
        - Hashtag relevance
        
        Provide specific, actionable feedback."""),
        HumanMessage(content=f"""Review this LinkedIn post:

{state['draft_post']}

Is this post ready to publish? Provide brief feedback (2-3 sentences).""")
    ]
    
    response = llm.invoke(messages)
    feedback = response.content
    
    print(f"✓ Feedback: {feedback[:100]}...")
    return {"feedback": feedback}


def refine_post_node(state: AgentState) -> AgentState:
    """Node 5: Refine post based on feedback"""
    print("\n✨ Refining post...")
    
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.7)
    
    messages = [
        SystemMessage(content="You are refining a LinkedIn post based on editorial feedback. Make improvements while maintaining the core message."),
        HumanMessage(content=f"""Original post:
{state['draft_post']}

Feedback:
{state['feedback']}

Create an improved version addressing the feedback.""")
    ]
    
    response = llm.invoke(messages)
    final_post = response.content
    
    print(f"✓ Post refined")
    return {"final_post": final_post, "iteration": state['iteration'] + 1}


def decide_if_refined(state: AgentState) -> str:
    """Decide if we need another refinement iteration"""
    if state['iteration'] >= 2:  # Max 2 iterations
        return "send_telegram"
    
    # Simple check: if feedback contains positive words, we're done
    positive_words = ['good', 'ready', 'great', 'excellent', 'well', 'strong']
    if any(word in state['feedback'].lower() for word in positive_words):
        return "send_telegram"
    
    return "refine"


# ==================== TELEGRAM INTEGRATION ====================
class TelegramPublisher:
    """Handles sending posts to Telegram"""
    
    def __init__(self, bot_token: str, chat_id: str):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.bot = Bot(token=bot_token)
    
    async def send_message(self, message: str) -> Dict:
        """Send message to Telegram"""
        try:
            # Split long messages if needed (Telegram limit: 4096 chars)
            if len(message) > 4000:
                # Send in chunks
                chunks = [message[i:i+4000] for i in range(0, len(message), 4000)]
                for chunk in chunks:
                    await self.bot.send_message(
                        chat_id=self.chat_id,
                        text=chunk,
                        parse_mode='Markdown'
                    )
                return {"success": True, "message": "Message sent in multiple parts"}
            else:
                await self.bot.send_message(
                    chat_id=self.chat_id,
                    text=message,
                    parse_mode='Markdown'
                )
                return {"success": True, "message": "Message sent successfully"}
        except TelegramError as e:
            return {"success": False, "message": f"Telegram error: {str(e)}"}
        except Exception as e:
            return {"success": False, "message": f"Error: {str(e)}"}


def send_to_telegram_node(state: AgentState) -> AgentState:
    """Node 6: Send the final post to Telegram"""
    print("\n📤 Sending to Telegram...")
    
    bot_token = os.getenv('TELEGRAM_BOT_TOKEN')
    chat_id = os.getenv('TELEGRAM_CHAT_ID')
    
    if not bot_token or not chat_id:
        print("❌ Telegram credentials not found!")
        return {
            "telegram_sent": False,
            "telegram_response": "Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID"
        }
    
    # Prepare the message
    post_content = state['final_post'] if state['final_post'] else state['draft_post']
    
    # Format for Telegram
    telegram_message = f"""🤖 *AI News LinkedIn Post*
{'='*40}

{post_content}

{'='*40}
📅 Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    # Send to Telegram
    publisher = TelegramPublisher(bot_token, chat_id)
    
    # Run async function
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    result = loop.run_until_complete(publisher.send_message(telegram_message))
    loop.close()
    
    if result['success']:
        print(f"✅ Successfully sent to Telegram!")
    else:
        print(f"❌ Failed to send: {result['message']}")
    
    return {
        "telegram_sent": result['success'],
        "telegram_response": result['message']
    }


# ==================== BUILD GRAPH ====================
def create_linkedin_agent():
    """Create the LangGraph agent"""
    
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("fetch_news", fetch_news_node)
    workflow.add_node("analyze_trends", analyze_trends_node)
    workflow.add_node("generate_post", generate_post_node)
    workflow.add_node("review_post", review_post_node)
    workflow.add_node("refine_post", refine_post_node)
    workflow.add_node("send_telegram", send_to_telegram_node)
    
    # Define edges
    workflow.set_entry_point("fetch_news")
    workflow.add_edge("fetch_news", "analyze_trends")
    workflow.add_edge("analyze_trends", "generate_post")
    workflow.add_edge("generate_post", "review_post")
    
    # Conditional edge: refine or send to telegram
    workflow.add_conditional_edges(
        "review_post",
        decide_if_refined,
        {
            "refine": "refine_post",
            "send_telegram": "send_telegram"
        }
    )
    workflow.add_edge("refine_post", "review_post")
    workflow.add_edge("send_telegram", END)
    
    return workflow.compile()


# ==================== MAIN EXECUTION ====================
def main():
    """Run the agent"""
    
    # Set your API keys
    os.environ['ANTHROPIC_API_KEY'] = 'your-anthropic-api-key-here'
    # os.environ['NEWSAPI_KEY'] = 'your-newsapi-key-here'  # Optional
    
    # Telegram credentials (REQUIRED for sending posts)
    os.environ['TELEGRAM_BOT_TOKEN'] = 'your-telegram-bot-token'  # From @BotFather
    os.environ['TELEGRAM_CHAT_ID'] = 'your-chat-id'  # From @userinfobot
    
    print("🚀 AI News to LinkedIn Post Agent + Telegram")
    print("=" * 50)
    
    # Create and run agent
    agent = create_linkedin_agent()
    
    # Execute
    result = agent.invoke({
        "news_articles": [],
        "selected_trend": "",
        "draft_post": "",
        "final_post": "",
        "iteration": 0,
        "feedback": "",
        "telegram_sent": False,
        "telegram_response": ""
    })
    
    # Display results
    print("\n" + "=" * 50)
    print("📊 RESULTS")
    print("=" * 50)
    
    print(f"\n📰 Articles Analyzed: {len(result['news_articles'])}")
    print(f"\n🎯 Selected Trend:\n{result['selected_trend']}")
    print(f"\n📝 FINAL LINKEDIN POST:\n")
    print("-" * 50)
    final_content = result['final_post'] if result['final_post'] else result['draft_post']
    print(final_content)
    print("-" * 50)
    
    # Telegram status
    print(f"\n📤 Telegram Status:")
    if result['telegram_sent']:
        print("✅ Successfully sent to Telegram!")
    else:
        print(f"❌ Failed to send to Telegram: {result['telegram_response']}")
    
    # Save to file
    with open('linkedin_post.txt', 'w', encoding='utf-8') as f:
        f.write(final_content)
        f.write(f"\n\n---\nTelegram Sent: {result['telegram_sent']}\n")
        f.write(f"Response: {result['telegram_response']}\n")
    
    print("\n✅ Post saved to 'linkedin_post.txt'")


if __name__ == "__main__":
    main()