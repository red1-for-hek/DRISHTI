# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DRISHTI Auto Data Collector                                                ║
# ║  Scrapes Wikipedia, Reddit, StackOverflow, news, and more                   ║
# ║  Creates high-quality instruction-response training pairs                   ║
# ║  Run on: Kaggle / Colab / Any machine                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# =============================================================================
# CELL 1: Install dependencies
# =============================================================================
# %%
!pip install -q datasets requests beautifulsoup4 trafilatura feedparser tqdm

# =============================================================================
# CELL 2: Configuration
# =============================================================================
# %%
import os, json, random, time, re, hashlib
from datetime import datetime, timedelta
from pathlib import Path
from tqdm import tqdm

# Where to save collected data
OUTPUT_DIR = Path("/kaggle/working/drishti_training_data")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Collection targets
TARGETS = {
    "general": {
        "wikipedia_categories": [
            "Science", "Technology", "History", "Philosophy", "Mathematics",
            "Geography", "Literature", "Art", "Music", "Economics",
            "Psychology", "Sociology", "Physics", "Chemistry", "Biology",
            "Computer_science", "Artificial_intelligence", "Climate_change",
            "World_War_II", "Space_exploration", "Bangladesh",
        ],
        "reddit_subs": ["explainlikeimfive", "AskScience", "todayilearned", "askhistorians"],
    },
    "coding": {
        "reddit_subs": ["learnprogramming", "Python", "webdev", "MachineLearning"],
        "stackoverflow_tags": ["python", "javascript", "machine-learning", "algorithms"],
    },
    "reasoning": {
        "reddit_subs": ["philosophy", "changemyview", "DebateReligion", "AskPhilosophy"],
        "wikipedia_categories": ["Logic", "Critical_thinking", "Formal_sciences"],
    },
    "math": {
        "reddit_subs": ["learnmath", "math", "statistics"],
        "wikipedia_categories": ["Calculus", "Linear_algebra", "Probability_theory", "Number_theory"],
    },
}

HEADERS = {
    "User-Agent": "DRISHTI-DataCollector/1.0 (Bangladesh AI Research; contact: red1-for-hek)"
}

# =============================================================================
# CELL 3: Wikipedia scraper — extracts knowledge articles
# =============================================================================
# %%
import requests
from bs4 import BeautifulSoup

def scrape_wikipedia_category(category: str, max_articles: int = 50) -> list:
    """Scrape articles from a Wikipedia category, extract clean text."""
    results = []
    api_url = "https://en.wikipedia.org/w/api.php"

    # Get articles in category
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"Category:{category}",
        "cmlimit": str(max_articles),
        "cmtype": "page",
        "format": "json",
    }
    try:
        resp = requests.get(api_url, params=params, headers=HEADERS, timeout=15)
        data = resp.json()
        pages = data.get("query", {}).get("categorymembers", [])
    except Exception as e:
        print(f"  Error fetching category {category}: {e}")
        return results

    for page in pages:
        title = page["title"]
        # Get article content
        content_params = {
            "action": "query",
            "titles": title,
            "prop": "extracts",
            "explaintext": "true",
            "exsectionformat": "plain",
            "format": "json",
        }
        try:
            resp = requests.get(api_url, params=content_params, headers=HEADERS, timeout=15)
            pages_data = resp.json().get("query", {}).get("pages", {})
            for pid, pdata in pages_data.items():
                text = pdata.get("extract", "")
                if len(text) > 500:
                    results.append({
                        "title": title,
                        "content": text[:8000],  # Cap at 8k chars
                        "source": f"wikipedia:{category}",
                        "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                    })
        except Exception as e:
            print(f"  Error fetching {title}: {e}")
            continue
        time.sleep(0.5)  # Rate limit

    return results


def collect_wikipedia(categories: list, max_per_category: int = 30) -> list:
    """Collect articles from multiple Wikipedia categories."""
    all_articles = []
    for cat in tqdm(categories, desc="Wikipedia categories"):
        articles = scrape_wikipedia_category(cat, max_per_category)
        all_articles.extend(articles)
        print(f"  {cat}: {len(articles)} articles")
        time.sleep(1)
    return all_articles

# =============================================================================
# CELL 4: Reddit scraper — extracts Q&A pairs from subreddits
# =============================================================================
# %%

def scrape_reddit_sub(subreddit: str, sort: str = "top", time_filter: str = "month",
                      limit: int = 50) -> list:
    """Scrape top posts + top comments from a subreddit using public JSON API."""
    results = []
    url = f"https://www.reddit.com/r/{subreddit}/{sort}.json?t={time_filter}&limit={limit}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            print(f"  Reddit {subreddit}: HTTP {resp.status_code}")
            return results
        data = resp.json()
        posts = data.get("data", {}).get("children", [])
    except Exception as e:
        print(f"  Error fetching r/{subreddit}: {e}")
        return results

    for post in posts:
        pdata = post.get("data", {})
        title = pdata.get("title", "")
        selftext = pdata.get("selftext", "")
        score = pdata.get("score", 0)
        num_comments = pdata.get("num_comments", 0)

        if score < 10 or not title:
            continue

        # Get top comments for this post
        post_id = pdata.get("id", "")
        comments_text = ""
        if num_comments > 0 and post_id:
            try:
                comment_url = f"https://www.reddit.com/r/{subreddit}/comments/{post_id}.json?limit=5&sort=top"
                cresp = requests.get(comment_url, headers=HEADERS, timeout=15)
                if cresp.status_code == 200:
                    cdata = cresp.json()
                    if len(cdata) > 1:
                        comment_children = cdata[1].get("data", {}).get("children", [])
                        for c in comment_children[:3]:
                            body = c.get("data", {}).get("body", "")
                            if body and len(body) > 50 and body != "[deleted]" and body != "[removed]":
                                comments_text += body + "\n\n"
                time.sleep(1)
            except Exception:
                pass

        question = title
        if selftext:
            question += f"\n\n{selftext[:2000]}"

        answer = comments_text.strip()
        if len(answer) > 100:
            results.append({
                "question": question,
                "answer": answer[:4000],
                "source": f"reddit:r/{subreddit}",
                "score": score,
            })

    return results


def collect_reddit(subreddits: list, limit_per_sub: int = 40) -> list:
    """Collect Q&A pairs from multiple subreddits."""
    all_pairs = []
    for sub in tqdm(subreddits, desc="Reddit subreddits"):
        pairs = scrape_reddit_sub(sub, limit=limit_per_sub)
        all_pairs.extend(pairs)
        print(f"  r/{sub}: {len(pairs)} Q&A pairs")
        time.sleep(2)
    return all_pairs

# =============================================================================
# CELL 5: News collector — gets recent headlines and summaries via RSS
# =============================================================================
# %%
import feedparser

NEWS_FEEDS = {
    "tech": [
        "https://feeds.arstechnica.com/arstechnica/index",
        "https://hnrss.org/best?count=30",
        "https://www.theverge.com/rss/index.xml",
    ],
    "science": [
        "https://www.sciencedaily.com/rss/all.xml",
        "https://phys.org/rss-feed/",
    ],
    "world": [
        "https://feeds.bbci.co.uk/news/rss.xml",
        "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
    ],
    "bangladesh": [
        "https://www.thedailystar.net/frontpage/rss.xml",
        "https://bdnews24.com/feed/en",
    ],
}


def collect_news(max_per_feed: int = 20) -> list:
    """Collect recent news articles from RSS feeds."""
    results = []
    for category, feeds in NEWS_FEEDS.items():
        for feed_url in feeds:
            try:
                feed = feedparser.parse(feed_url)
                for entry in feed.entries[:max_per_feed]:
                    title = entry.get("title", "")
                    summary = entry.get("summary", "") or entry.get("description", "")
                    link = entry.get("link", "")
                    published = entry.get("published", "")

                    # Try to get full content
                    content = ""
                    if hasattr(entry, "content") and entry.content:
                        content = entry.content[0].get("value", "")

                    # Clean HTML
                    if content:
                        soup = BeautifulSoup(content, "html.parser")
                        content = soup.get_text(strip=True)[:4000]
                    elif summary:
                        soup = BeautifulSoup(summary, "html.parser")
                        content = soup.get_text(strip=True)[:4000]

                    if title and content and len(content) > 100:
                        results.append({
                            "title": title,
                            "content": content,
                            "source": f"news:{category}",
                            "url": link,
                            "published": published,
                        })
            except Exception as e:
                print(f"  Feed error ({feed_url}): {e}")
            time.sleep(0.5)
    print(f"Collected {len(results)} news articles")
    return results

# =============================================================================
# CELL 6: StackOverflow scraper — high-quality coding Q&A
# =============================================================================
# %%

def scrape_stackoverflow(tag: str, max_questions: int = 30) -> list:
    """Scrape top voted Q&A from StackOverflow for a tag."""
    results = []
    # Public API (no key needed, 300 requests/day/IP)
    api_url = "https://api.stackexchange.com/2.3/questions"
    params = {
        "order": "desc",
        "sort": "votes",
        "tagged": tag,
        "site": "stackoverflow",
        "filter": "withbody",
        "pagesize": str(min(max_questions, 30)),
    }
    try:
        resp = requests.get(api_url, params=params, timeout=15)
        data = resp.json()
        items = data.get("items", [])
    except Exception as e:
        print(f"  SO error for {tag}: {e}")
        return results

    for item in items:
        title = item.get("title", "")
        body = item.get("body", "")
        answers_count = item.get("answer_count", 0)
        qid = item.get("question_id")

        if not qid or answers_count == 0:
            continue

        # Clean question body
        soup = BeautifulSoup(body, "html.parser")
        question_text = f"{title}\n\n{soup.get_text(strip=True)[:2000]}"

        # Get accepted/top answer
        try:
            ans_url = f"https://api.stackexchange.com/2.3/questions/{qid}/answers"
            ans_params = {
                "order": "desc", "sort": "votes", "site": "stackoverflow",
                "filter": "withbody", "pagesize": "1",
            }
            ans_resp = requests.get(ans_url, params=ans_params, timeout=15)
            ans_data = ans_resp.json()
            ans_items = ans_data.get("items", [])
            if ans_items:
                ans_body = ans_items[0].get("body", "")
                ans_soup = BeautifulSoup(ans_body, "html.parser")
                answer_text = ans_soup.get_text(strip=True)[:4000]
                if len(answer_text) > 50:
                    results.append({
                        "question": question_text,
                        "answer": answer_text,
                        "source": f"stackoverflow:{tag}",
                        "score": item.get("score", 0),
                    })
        except Exception:
            pass
        time.sleep(0.5)

    return results


def collect_stackoverflow(tags: list) -> list:
    """Collect Q&A pairs from multiple SO tags."""
    all_pairs = []
    for tag in tqdm(tags, desc="StackOverflow tags"):
        pairs = scrape_stackoverflow(tag, max_questions=25)
        all_pairs.extend(pairs)
        print(f"  [{tag}]: {len(pairs)} Q&A pairs")
        time.sleep(2)
    return all_pairs

# =============================================================================
# CELL 7: Convert raw data → instruction-response training format
# =============================================================================
# %%

def wikipedia_to_instructions(articles: list) -> list:
    """Convert Wikipedia articles into instruction-response pairs."""
    instructions = []
    templates = [
        "Explain {topic} in detail.",
        "What is {topic}? Give a comprehensive overview.",
        "Tell me everything about {topic}.",
        "Write a detailed explanation of {topic}.",
        "I want to learn about {topic}. Can you explain it?",
        "Summarize the key points about {topic}.",
        "What are the most important things to know about {topic}?",
        "Give me a thorough breakdown of {topic}.",
    ]
    for article in articles:
        title = article["title"]
        content = article["content"]

        # Skip very short articles
        if len(content) < 300:
            continue

        # Pick a random instruction template
        template = random.choice(templates)
        instruction = template.format(topic=title)

        instructions.append({
            "instruction": instruction,
            "response": content,
            "source": article["source"],
            "data_type": "knowledge",
        })

    return instructions


def reddit_to_instructions(pairs: list) -> list:
    """Convert Reddit Q&A into instruction-response format."""
    instructions = []
    for pair in pairs:
        if len(pair["answer"]) < 100:
            continue
        instructions.append({
            "instruction": pair["question"],
            "response": pair["answer"],
            "source": pair["source"],
            "data_type": "qa",
        })
    return instructions


def news_to_instructions(articles: list) -> list:
    """Convert news articles into 'current events' training data."""
    instructions = []
    templates = [
        "What's the latest news about {topic}?",
        "Tell me about: {topic}",
        "Summarize this recent news: {topic}",
        "What happened with {topic}?",
    ]
    for article in articles:
        template = random.choice(templates)
        instruction = template.format(topic=article["title"])
        response = f"{article['title']}\n\n{article['content']}"
        if article.get("published"):
            response += f"\n\n(Published: {article['published']})"
        instructions.append({
            "instruction": instruction,
            "response": response,
            "source": article["source"],
            "data_type": "news",
        })
    return instructions


def stackoverflow_to_instructions(pairs: list) -> list:
    """Convert StackOverflow Q&A into coding instruction format."""
    instructions = []
    for pair in pairs:
        if len(pair["answer"]) < 80:
            continue
        instructions.append({
            "instruction": pair["question"],
            "response": pair["answer"],
            "source": pair["source"],
            "data_type": "coding_qa",
        })
    return instructions

# =============================================================================
# CELL 8: Deduplication
# =============================================================================
# %%

def deduplicate(instructions: list) -> list:
    """Remove duplicate instructions based on content hash."""
    seen = set()
    unique = []
    for item in instructions:
        # Hash the instruction text to detect near-duplicates
        h = hashlib.md5(item["instruction"].lower().encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(item)
    print(f"Deduplication: {len(instructions)} → {len(unique)} unique pairs")
    return unique

# =============================================================================
# CELL 9: RUN THE FULL COLLECTION PIPELINE
# =============================================================================
# %%

print("=" * 60)
print("DRISHTI Auto Data Collection Pipeline")
print(f"Started: {datetime.utcnow().isoformat()}")
print("=" * 60)

all_instructions = []

# --- General knowledge (Wikipedia) ---
print("\n📚 Collecting Wikipedia articles...")
wiki_cats = []
for target in TARGETS.values():
    wiki_cats.extend(target.get("wikipedia_categories", []))
wiki_cats = list(set(wiki_cats))
wiki_articles = collect_wikipedia(wiki_cats, max_per_category=25)
wiki_instructions = wikipedia_to_instructions(wiki_articles)
all_instructions.extend(wiki_instructions)
print(f"  Wikipedia: {len(wiki_instructions)} instruction pairs")

# --- Reddit Q&A ---
print("\n💬 Collecting Reddit Q&A...")
reddit_subs = []
for target in TARGETS.values():
    reddit_subs.extend(target.get("reddit_subs", []))
reddit_subs = list(set(reddit_subs))
reddit_pairs = collect_reddit(reddit_subs, limit_per_sub=35)
reddit_instructions = reddit_to_instructions(reddit_pairs)
all_instructions.extend(reddit_instructions)
print(f"  Reddit: {len(reddit_instructions)} instruction pairs")

# --- News ---
print("\n📰 Collecting news articles...")
news_articles = collect_news(max_per_feed=15)
news_instructions = news_to_instructions(news_articles)
all_instructions.extend(news_instructions)
print(f"  News: {len(news_instructions)} instruction pairs")

# --- StackOverflow ---
print("\n💻 Collecting StackOverflow Q&A...")
so_tags = []
for target in TARGETS.values():
    so_tags.extend(target.get("stackoverflow_tags", []))
so_tags = list(set(so_tags))
so_pairs = collect_stackoverflow(so_tags)
so_instructions = stackoverflow_to_instructions(so_pairs)
all_instructions.extend(so_instructions)
print(f"  StackOverflow: {len(so_instructions)} instruction pairs")

# --- Deduplicate ---
print("\n🔄 Deduplicating...")
all_instructions = deduplicate(all_instructions)

# --- Shuffle ---
random.shuffle(all_instructions)

# --- Save ---
timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
output_file = OUTPUT_DIR / f"drishti_data_{timestamp}.jsonl"
with open(output_file, "w", encoding="utf-8") as f:
    for item in all_instructions:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"\n{'=' * 60}")
print(f"✅ COLLECTION COMPLETE!")
print(f"   Total instruction pairs: {len(all_instructions)}")
print(f"   Saved to: {output_file}")
print(f"   Breakdown:")
for dtype in ["knowledge", "qa", "news", "coding_qa"]:
    count = sum(1 for i in all_instructions if i.get("data_type") == dtype)
    print(f"     {dtype}: {count}")
print(f"{'=' * 60}")

# =============================================================================
# CELL 10: Split into per-model training sets
# =============================================================================
# %%

# Split data by what each model should learn
MODEL_DATA_MAP = {
    "general": ["knowledge", "qa", "news"],
    "coding":  ["coding_qa"],
    "reasoning": ["knowledge", "qa"],
    "math": [],  # Math needs special synthetic data, handled below
}

for model_name, data_types in MODEL_DATA_MAP.items():
    if not data_types:
        continue
    model_data = [i for i in all_instructions if i.get("data_type") in data_types]
    if model_data:
        model_file = OUTPUT_DIR / f"drishti_{model_name}_data.jsonl"
        with open(model_file, "w", encoding="utf-8") as f:
            for item in model_data:
                # Format as ChatML for training
                record = {
                    "messages": [
                        {"role": "system", "content": "You are DRISHTI, the most advanced AI from Bangladesh. Be direct, helpful, and knowledgeable."},
                        {"role": "user", "content": item["instruction"]},
                        {"role": "assistant", "content": item["response"]},
                    ]
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"  {model_name}: {len(model_data)} pairs → {model_file}")

print("\n✅ Per-model training data ready!")
print("Upload these to your Kaggle dataset or HuggingFace for fine-tuning.")

# =============================================================================
# CELL 11: Upload collected data to HuggingFace
# =============================================================================
# %%
from huggingface_hub import HfApi, login

HF_TOKEN = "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"
login(token=HF_TOKEN)

api = HfApi()

# Create dataset repo if needed
dataset_repo = "red1-for-hek/drishti-training-data"
try:
    api.create_repo(dataset_repo, repo_type="dataset", exist_ok=True, private=True)
    print(f"Dataset repo: {dataset_repo}")
except Exception as e:
    print(f"Repo creation: {e}")

# Upload all JSONL files
for jsonl_file in OUTPUT_DIR.glob("*.jsonl"):
    api.upload_file(
        path_or_fileobj=str(jsonl_file),
        path_in_repo=jsonl_file.name,
        repo_id=dataset_repo,
        repo_type="dataset",
    )
    print(f"  Uploaded: {jsonl_file.name}")

print("✅ All training data uploaded to HuggingFace!")
