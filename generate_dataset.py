"""
generate_dataset.py
-------------------
Generates a synthetic but realistic labelled dataset of REAL and FAKE
news articles and saves it as news_dataset.csv in the same folder.

Run:  python data/generate_dataset.py
"""

import random
import csv
import os

random.seed(42)

# ── Real-news templates ────────────────────────────────────────────────────────
REAL_TEMPLATES = [
    "Scientists at {uni} published research in {journal} confirming that {finding}.",
    "The {country} government announced {policy} following months of parliamentary debate.",
    "According to official {agency} data, {stat} in {year}.",
    "{official}, speaking at a press conference, stated that {quote}.",
    "A new study by {uni} researchers found evidence that {finding}.",
    "World leaders gathered in {city} for the {event} summit to discuss {topic}.",
    "The {sport} championship was won by {team} with a final score of {score}.",
    "Health authorities confirmed {num} cases of {disease} have been reported in {region}.",
    "Stock markets closed {direction} on {day} as investors reacted to {event}.",
    "NASA scientists have detected {discovery} using the {telescope} telescope.",
    "The United Nations released a report stating that {finding} affects {region}.",
    "{company} CEO announced {policy} at the annual shareholders meeting.",
    "Researchers from {uni} and {uni2} collaborated to study {topic}, finding {finding}.",
    "Government officials confirmed the {policy} will take effect from {month} {year}.",
    "Medical experts at {hospital} have developed a new treatment for {disease}.",
]

REAL_WORDS = {
    "uni": ["Harvard University", "MIT", "Stanford University", "Oxford University",
             "Cambridge University", "Johns Hopkins University", "UCLA"],
    "uni2": ["Yale University", "Princeton University", "Columbia University", "Caltech"],
    "journal": ["Nature", "Science", "The Lancet", "JAMA", "Cell", "PNAS"],
    "finding": [
        "climate change accelerates ice melt in polar regions",
        "regular exercise reduces cardiovascular disease risk by 30%",
        "sleep deprivation negatively impacts cognitive performance",
        "air quality improvements have reduced respiratory illness rates",
        "renewable energy costs have fallen significantly over the past decade",
        "early childhood education improves long-term economic outcomes",
    ],
    "country": ["The United States", "Germany", "Japan", "Canada", "Australia", "France"],
    "policy": [
        "new infrastructure investment plan worth billions",
        "updated environmental protection regulations",
        "expanded healthcare coverage for low-income families",
        "revised immigration processing procedures",
        "new cybersecurity framework for critical infrastructure",
    ],
    "agency": ["Census Bureau", "CDC", "WHO", "NOAA", "IMF", "World Bank"],
    "stat": [
        "unemployment fell to 3.8 percent",
        "GDP growth reached 2.4 percent annually",
        "renewable energy accounts for 28 percent of electricity generation",
        "life expectancy increased to 79.2 years",
    ],
    "year": ["2022", "2023", "2024"],
    "official": ["The Prime Minister", "The Health Secretary", "A senior WHO official",
                  "The Finance Minister", "The UN Secretary-General"],
    "quote": [
        "the new measures will protect public health",
        "economic indicators remain stable despite global uncertainty",
        "international cooperation is essential to address climate change",
        "the government remains committed to fiscal responsibility",
    ],
    "city": ["Geneva", "Brussels", "New York", "Tokyo", "Paris", "Vienna"],
    "event": ["G20", "Climate Action", "World Health", "Economic Forum", "Security Council"],
    "topic": ["global trade", "public health", "climate policy", "digital governance",
               "nuclear non-proliferation"],
    "sport": ["Football World Cup", "NBA", "Wimbledon", "Cricket World Cup", "Olympics"],
    "team": ["Argentina", "the Los Angeles Lakers", "Spain", "India", "USA"],
    "score": ["3-1", "4-2", "112-108", "6-4, 7-5", "287/4"],
    "num": ["143", "2,300", "47", "15,000", "892"],
    "disease": ["influenza", "dengue fever", "measles", "COVID-19 variant", "hepatitis A"],
    "region": ["Southeast Asia", "Sub-Saharan Africa", "the Pacific Northwest",
                "Western Europe", "South America"],
    "direction": ["higher", "lower", "flat"],
    "day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
    "discovery": ["a new exoplanet in the habitable zone", "unusual radio signals from a distant galaxy",
                   "evidence of water ice on Mars", "a previously unknown asteroid"],
    "telescope": ["James Webb Space", "Hubble", "Chandra X-ray", "Very Large Array"],
    "company": ["Apple", "Microsoft", "Amazon", "Google", "Tesla"],
    "hospital": ["Mayo Clinic", "Johns Hopkins Hospital", "Cleveland Clinic", "Mass General"],
    "month": ["January", "April", "July", "October"],
}

# ── Fake-news templates ────────────────────────────────────────────────────────
FAKE_TEMPLATES = [
    "BREAKING: {celebrity} caught secretly {action} — mainstream media WON'T report this!",
    "Doctors HATE this one weird trick that {claim} — {authority} is trying to hide it!",
    "EXPOSED: {conspiracy} — share before this gets DELETED!",
    "You won't BELIEVE what {official} just admitted behind closed doors about {topic}!",
    "{substance} PROVEN to {effect} in just {days} days — Big Pharma doesn't want you to know!",
    "SHOCKING: The government is secretly {action2} — whistleblower reveals ALL!",
    "{celebrity} CONFIRMS {conspiracy2} in bombshell interview that was IMMEDIATELY taken down.",
    "New LEAKED documents prove {claim2} — the deep state is panicking!",
    "ALERT: {substance2} in your {product} is causing {effect2} — spread this NOW!",
    "MUST READ: {official2} admits {claim3} was all a lie! The truth will SHOCK you!",
    "Scientists SILENCED after discovering {fake_finding} — globalists are covering it up!",
    "{num2} people have already died from {product2} but {agency2} keeps HIDING the truth!",
    "This {food} CURES {disease2} overnight — doctors are FURIOUS they can't sell you pills!",
    "DECLASSIFIED: {country2} has been {action3} for decades with {partner} — wake up sheeple!",
    "Billionaire {celeb2} funds secret program to {action4} — your {product3} is already infected!",
]

FAKE_WORDS = {
    "celebrity": ["A-list actor", "Pop music superstar", "Famous billionaire",
                    "Renowned athlete", "Hollywood director"],
    "action": ["funding a global mind-control programme", "meeting with reptilian overlords",
                 "hiding evidence of alien contact", "controlling world governments"],
    "claim": ["cures all cancers instantly", "reverses ageing completely",
               "gives you superhuman memory", "eliminates all viruses"],
    "authority": ["Big Pharma", "The Deep State", "Global elites", "The Cabal",
                   "The mainstream media"],
    "conspiracy": [
        "The moon landing was entirely staged in a Hollywood studio",
        "5G towers are being used to control human behaviour",
        "The global elite are putting microchips in vaccines",
        "Climate change data is completely fabricated by scientists",
        "The earth is actually flat and NASA knows it",
    ],
    "official": ["A top government insider", "A secret White House source",
                   "A whistleblower from the CIA", "A former CDC director"],
    "topic": ["the real cause of all pandemics", "the global population reduction plan",
               "chemtrails poisoning the water supply", "who really controls the banks"],
    "substance": ["Bleach", "Colloidal silver", "Essential oils", "Miracle mineral solution"],
    "effect": ["destroy cancer cells", "cure diabetes permanently", "eliminate all toxins",
                "regrow lost hair and teeth"],
    "days": ["3", "7", "14", "21"],
    "action2": ["poisoning the water supply", "tracking every citizen via phones",
                  "planning a massive population reduction", "censoring all real scientists"],
    "celebrity": ["Famous actor John X", "Singer celebrity Y", "Tech billionaire Z"],
    "conspiracy2": [
        "the earth is hollow and inhabited",
        "elections are decided by a secret council",
        "the moon is an artificial satellite",
        "COVID was engineered in a lab to reduce population",
    ],
    "claim2": [
        "the president is actually a body double",
        "vaccines contain live parasites visible under microscope",
        "chemtrails are a government weather control program",
        "the Federal Reserve prints money to fund secret wars",
    ],
    "substance2": ["Fluoride", "Aspartame", "Glyphosate", "MSG", "BPA"],
    "product": ["tap water", "breakfast cereal", "table salt", "vegetable oil", "bread"],
    "effect2": ["lower your IQ", "cause infertility", "trigger autism",
                  "make you easier to control", "accelerate cancer growth"],
    "official2": ["The WHO director", "A top Pfizer scientist", "A former FDA commissioner",
                    "A CDC whistleblower"],
    "claim3": [
        "the pandemic mortality figures",
        "the official vaccine safety data",
        "the climate temperature records",
        "the official unemployment statistics",
    ],
    "fake_finding": [
        "sunlight alone cures all autoimmune diseases",
        "the government can control weather with satellites",
        "drinking bleach water eliminates cancer",
        "humans only use 10% of their DNA — the rest is alien",
    ],
    "num2": ["Thousands of", "Millions of", "Hundreds of thousands of"],
    "product2": ["this vaccine", "5G radiation", "chemtrail exposure", "fluoridated water"],
    "agency2": ["The CDC", "The WHO", "Big Pharma", "The mainstream media", "The FDA"],
    "food": ["lemon juice", "turmeric", "baking soda", "apple cider vinegar", "garlic"],
    "disease2": ["cancer", "diabetes", "arthritis", "Alzheimer's", "heart disease"],
    "country2": ["The Illuminati", "A secret shadow government", "Global banking cartels",
                   "The New World Order"],
    "action3": ["poisoning global food supplies", "controlling all world leaders",
                  "engineering every major war", "suppressing free energy technology"],
    "partner": ["alien civilisations", "reptilian shapeshifters", "Freemasons",
                  "satanic global elites"],
    "celeb2": ["Elon Musk", "Bill Gates", "George Soros", "Jeff Bezos"],
    "action4": ["implant nanobots via Wi-Fi", "harvest human consciousness",
                  "replace world leaders with clones", "control all AI systems"],
    "product3": ["smartphone", "smart TV", "router", "microwave oven"],
}


def fill_template(template, word_dict):
    """Fill placeholders in a template using random words from word_dict."""
    result = template
    # Find all {key} placeholders
    import re
    keys = re.findall(r'\{(\w+)\}', template)
    for key in keys:
        if key in word_dict:
            result = result.replace('{' + key + '}', random.choice(word_dict[key]), 1)
    return result


def generate_dataset(n_real=500, n_fake=500, output_path="data/news_dataset.csv"):
    rows = []

    for _ in range(n_real):
        template = random.choice(REAL_TEMPLATES)
        text = fill_template(template, REAL_WORDS)
        rows.append({"text": text, "label": "REAL"})

    for _ in range(n_fake):
        template = random.choice(FAKE_TEMPLATES)
        text = fill_template(template, FAKE_WORDS)
        rows.append({"text": text, "label": "FAKE"})

    random.shuffle(rows)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[✓] Dataset saved → {output_path}  ({n_real} REAL + {n_fake} FAKE articles)")
    return output_path


if __name__ == "__main__":
    generate_dataset()
