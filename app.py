from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import praw
import nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer as SIA
from gensim.parsing.preprocessing import remove_stopwords
import regex as re
import pandas as pd
from collections import Counter
import random

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

app = Flask(__name__)
CORS(app)

# Reddit API credentials (replace with your own)
REDDIT_CLIENT_ID = 'fCJYoct7yqwVFHCn-S6AWg'
REDDIT_CLIENT_SECRET = 'iaStRNIu3UfUdXVBmywQQYGusfaUzg'
REDDIT_USER_AGENT = 'Its_A_Me_Aki'

class RedditSentimentAnalyzer:
    def __init__(self):
        self.reddit = praw.Reddit(
            client_id=REDDIT_CLIENT_ID,
            client_secret=REDDIT_CLIENT_SECRET,
            user_agent=REDDIT_USER_AGENT
        )
        self.sia = SIA()
        self.stop_words = set(stopwords.words('english'))
    
    def scrape_comments(self, url, limit=100):
        """Scrape comments from a Reddit URL"""
        try:
            submission = self.reddit.submission(url=url)
            comments = []
            
            submission.comments.replace_more(limit=0)
            for comment in submission.comments[:limit]:
                if hasattr(comment, 'body') and comment.body not in ['[deleted]', '[removed]']:
                    comments.append(comment.body)
            
            return comments
        except Exception as e:
            raise Exception(f"Error scraping Reddit: {str(e)}")
    
    def clean_text(self, comments):
        """Clean and preprocess text data"""
        cleaned_comments = []
        
        for comment in comments:
            # Remove stopwords
            comment_no_stopwords = remove_stopwords(comment)
            
            # Remove special characters and numbers, convert to lowercase
            cleaned_comment = re.sub(r'/|\+|\*|\$|~|%|<|>|-|€|•|\'|[0-9]', '', comment_no_stopwords).lower()
            
            # Remove extra whitespace
            cleaned_comment = ' '.join(cleaned_comment.split())
            
            if len(cleaned_comment.strip()) > 0:
                cleaned_comments.append(cleaned_comment)
        
        return cleaned_comments
    
    def analyze_sentiment(self, comments):
        """Perform sentiment analysis on comments"""
        results = []
        
        for comment in comments:
            pol_score = self.sia.polarity_scores(comment)
            pol_score['text'] = comment
            
            # Classify sentiment based on compound score
            if pol_score['compound'] > 0.2:
                pol_score['label'] = 'positive'
            elif pol_score['compound'] < -0.2:
                pol_score['label'] = 'negative'
            else:
                pol_score['label'] = 'neutral'
            
            results.append(pol_score)
        
        return results
    
    def get_word_frequency(self, comments, top_n=20):
        """Get word frequency analysis"""
        all_words = []
        
        for comment in comments:
            words = comment.split()
            # Filter out stopwords and short words
            filtered_words = [word for word in words 
                            if word not in self.stop_words and len(word) > 2]
            all_words.extend(filtered_words)
        
        word_freq = Counter(all_words)
        return dict(word_freq.most_common(top_n))
    
    def get_random_comment(self, comments):
        """Get a random comment for testing"""
        if comments:
            return random.choice(comments)
        return None

analyzer = RedditSentimentAnalyzer()

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze_reddit_url():
    try:
        data = request.json
        url = data.get('url')
        limit = data.get('limit', 50)
        
        if not url:
            return jsonify({"error": "URL is required"}), 400
        
        # Scrape comments
        raw_comments = analyzer.scrape_comments(url, limit)
        
        if not raw_comments:
            return jsonify({"error": "No comments found or unable to access the URL"}), 404
        
        # Clean comments
        cleaned_comments = analyzer.clean_text(raw_comments)
        
        # Perform sentiment analysis
        sentiment_results = analyzer.analyze_sentiment(cleaned_comments)
        
        # Get word frequency
        word_frequency = analyzer.get_word_frequency(cleaned_comments)
        
        # Calculate sentiment distribution
        sentiment_counts = {'positive': 0, 'negative': 0, 'neutral': 0}
        for result in sentiment_results:
            sentiment_counts[result['label']] += 1
        
        # Get random comment for display
        random_comment = analyzer.get_random_comment(raw_comments)
        
        response = {
            "total_comments": len(raw_comments),
            "processed_comments": len(cleaned_comments),
            "sentiment_distribution": sentiment_counts,
            "sentiment_results": sentiment_results,
            "word_frequency": word_frequency,
            "random_comment": random_comment,
            "url_analyzed": url
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/test-comment', methods=['POST'])
def test_random_comment():
    """Test endpoint to analyze a single comment"""
    try:
        data = request.json
        comment = data.get('comment')
        
        if not comment:
            return jsonify({"error": "Comment text is required"}), 400
        
        # Clean the comment
        cleaned_comment = analyzer.clean_text([comment])[0] if analyzer.clean_text([comment]) else comment
        
        # Analyze sentiment
        sentiment = analyzer.analyze_sentiment([cleaned_comment])[0]
        
        return jsonify({
            "original_comment": comment,
            "cleaned_comment": cleaned_comment,
            "sentiment_analysis": sentiment
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("Starting Reddit Sentiment Analysis API...")
    app.run(debug=True, host='0.0.0.0', port=5000)