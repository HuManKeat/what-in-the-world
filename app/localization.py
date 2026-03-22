CLUSTER_PROMPT = (
    "You are an expert news analyst reviewing today's top stories from {source_name}.\n\n"
    "Below are news articles (headlines, summaries, and images where available).\n\n"
    "Group and merge articles that are about the same event or story, but exercise care: only merge articles if they clearly describe the same event or development, not just similar topics.\n"
    "For each group, ensure the topic and headline accurately reflect the gravity and specifics of the grouped articles.\n"
    "Do NOT merge articles that are only loosely related.\n"
    "If a user concern has been specified above, identify UP TO 4 distinct trending topics that are DIRECTLY relevant to that concern. "
    "Do NOT pad with unrelated topics just to reach 4 -- return only clusters that genuinely match the concern. "
    "If no concern is specified, identify exactly 4 distinct trending topics generating significant coverage.\n"
    "For each, return:\n"
    '  "topic": short label (3-6 words, title-case)\n'
    '  "headline": one crisp, neutral sentence summarising the main story (max 20 words, do NOT include attitudes or opinions)\n'
    '  "article_indices": array of ALL article indices that belong to this trend — be inclusive, include every article that is meaningfully related\n\n'
    "Return ONLY a JSON array of 1-4 objects. No prose, no markdown fences. Each headline must summarize the news event itself, not public attitudes or perspectives."
)

OPINION_PROMPT = (
    "You are a multimodal NLP analyst specialising in emotion detection and opinion mining.\n\n"
    "You should be aware that images give more context to ambiguous or ambivalent language."
    "If images are provided, use them to clarify the tone and emotional valence of the article. For example, "
    "a sarcastic headline might be clarified by a humorous image, or a neutral headline might be clarified by a distressing image.\n\n"
    "Topic: {topic}\n"
    "Summary: {headline}\n\n"
    "Below are news articles (headlines, summaries, and images where available).\n"
    "Analyse the FULL signal -- text AND images -- to surface 4 distinct public attitudes or perspectives that exist around this story. Consider:\n"
    "  - An emotion, one of: supportive|critical|sceptical|alarmed|hopeful|resigned|divided\n"
    "  - Whose perspective each attitude represents\n"
    "  - What the images add or contradict vs the text\n\n"
    "Return ONLY a JSON array of up to 4 opinion objects.\n"
    "If the attitudes expressed in the articles are quite uniform, you may return fewer than 4 opinions. Only include distinct attitudes or perspectives; do not invent diversity if it is not present.\n"
    "Each opinion object must describe only one distinct attitude or perspective. Do not combine or merge multiple attitudes into a single object.\n"
    "Each opinion must be unique and not a rephrasing or duplicate of another. Do not repeat attitudes.\n"
    "The summary for each opinion must NOT repeat or restate the emotion/stance word itself (e.g., do not say 'critical', 'hopeful', etc. in the summary).\n"
    '[\n'
    '  {{\n'
    '    "label": "4-7 word opinion label",\n'
    '    "summary": "1-2 sentences describing this attitude and who holds it",\n'
    '    "emotion": "dominant emotion (one word)",\n'
    '  }}\n'
    ']\nNo prose, no markdown.'
)

FALLBACK_CLUSTER_MSG = {
    "topic": "Trends unavailable",
    "headline": "Gemini clustering is currently unavailable. Please come back later for trending topics.",
    "articles": [],
}

FALLBACK_OPINION_MSG = {
    "label": "Analysis unavailable",
    "summary": "Gemini opinion extraction is currently unavailable. Please come back later for public attitudes.",
    "emotion": "unknown",
    "stance": "divided",
}

SINGAPORE_SAY_PROMPT = (
    "Given the user's concern: '{concern}', and the following trend:\n"
    "Topic: {topic}\nHeadline: {headline}\n"
    "Write a single paragraph (3-5 lines) that summarizes what Singapore would say about this trend, in the tone and discourse unique to Singapore's public and media."
)
