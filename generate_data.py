import random
import pandas as pd

services = {
    "Web Development": [
        "I need a website for my business",
        "Build me an online store",
        "Create a portfolio website",
        "Develop a responsive web app",
        "Design a blog site"
    ],
    "App Development": [
        "I want a mobile app for Android",
        "Build me an iOS application",
        "Create a cross-platform app",
        "Develop a food delivery app",
        "Make a fitness tracking app"
    ],
    "Graphic Design": [
        "I need a company logo",
        "Design a flyer",
        "Create a business card",
        "Make a brochure",
        "Design a banner"
    ],
    "Content Writing": [
        "Write an article about AI",
        "I need blog posts",
        "Create SEO content",
        "Write a product description",
        "Draft a press release"
    ],
    "Data Analysis": [
        "Analyze sales data",
        "Create a dashboard",
        "Do predictive analysis",
        "Generate data reports",
        "Perform statistical analysis"
    ],
    "Digital Marketing": [
        "Promote my brand online",
        "Run a social media campaign",
        "Do SEO optimization",
        "Manage ads on Facebook",
        "Create a marketing strategy"
    ]
}

# Generate large dataset
data = []
for category, examples in services.items():
    for _ in range(2000):  # 2000 per category → 12,000 total
        text = random.choice(examples)
        # add slight variation
        variation = random.choice([
            "",
            " please",
            " as soon as possible",
            " for my company",
            " with modern design",
            " quickly"
        ])
        data.append({"text": text + variation, "label": category})

# Shuffle and save
random.shuffle(data)
df = pd.DataFrame(data)
df.to_csv("services_clean.csv", index=False)
print(f"✅ Dataset created with {len(df)} rows and saved to services_clean.csv")
