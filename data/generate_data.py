"""
Generates a synthetic-but-realistic civic complaints dataset for CivicPulse AI.
10 categories x template/keyword combinations = ~260 labeled complaints.
Run: python3 generate_data.py  (writes civic_complaints.csv in this folder)
"""
import csv
import random
import os

random.seed(42)

CATEGORIES = {
    "Pothole": {
        "department": "Roads & Highways",
        "templates": [
            "There is a large pothole on {loc} that has been there for {dur}.",
            "The road near {loc} is full of potholes, damaging vehicles daily.",
            "A deep pothole opened up on {loc} after the rain, it's a danger to two-wheelers.",
            "Potholes on {loc} have not been fixed despite multiple complaints.",
            "The main road at {loc} has crater-sized potholes causing traffic jams.",
        ],
    },
    "Streetlight": {
        "department": "Electrical / Public Works",
        "templates": [
            "The streetlight near {loc} has not been working for {dur}, making the road unsafe at night.",
            "Several streetlights on {loc} are flickering or completely dead.",
            "It's pitch dark at {loc} every night because the streetlight pole is damaged.",
            "The streetlight outside {loc} was reported broken last month, still not fixed.",
            "Residents of {loc} are worried about safety due to non-functional streetlights.",
        ],
    },
    "Garbage_Waste": {
        "department": "Sanitation",
        "templates": [
            "Garbage has not been collected on {loc} for {dur}, it's overflowing onto the street.",
            "The garbage bin near {loc} is overflowing and attracting stray animals.",
            "There is an illegal garbage dumping spot near {loc} that keeps growing.",
            "Waste collection vehicles have skipped {loc} for the third week in a row.",
            "Rotting garbage near {loc} is causing a terrible smell and health concerns.",
        ],
    },
    "Water_Supply": {
        "department": "Water Board",
        "templates": [
            "There has been no water supply in {loc} for {dur}.",
            "The water pipeline near {loc} is leaking and wasting a lot of water.",
            "Residents of {loc} are getting discoloured, unsafe-looking tap water.",
            "Water supply timing in {loc} is erratic and unannounced.",
            "A burst water pipe on {loc} has been flooding the street for {dur}.",
        ],
    },
    "Drainage_Flooding": {
        "department": "Stormwater & Drainage",
        "templates": [
            "The drain near {loc} is blocked with plastic waste and overflowing during rain.",
            "{loc} floods every time it rains because the stormwater drain is clogged.",
            "Sewage water is backing up onto {loc} due to a blocked drain.",
            "Standing water on {loc} for {dur} is becoming a mosquito breeding ground.",
            "Heavy rain caused severe flooding on {loc}, homes are at risk of water entering.",
        ],
    },
    "Sanitation_PublicHealth": {
        "department": "Public Health",
        "templates": [
            "The public toilet near {loc} is unhygienic and has not been cleaned in {dur}.",
            "There is a foul smell near {loc} due to an open sewage line.",
            "Mosquito breeding near stagnant water at {loc} is causing dengue fears.",
            "The community health worker at {loc} PHC needs more medical supplies urgently.",
            "Stray dog bites have increased near {loc}, residents want vaccination drives.",
        ],
    },
    "Illegal_Construction": {
        "department": "Town Planning",
        "templates": [
            "An illegal extension is being built on {loc} without any approved plan.",
            "Construction on {loc} has encroached onto the public footpath.",
            "A building on {loc} is being constructed without safety compliance, risk of collapse.",
            "Unauthorized construction at {loc} is blocking the natural water flow.",
            "Residents suspect the new structure on {loc} violates zoning rules.",
        ],
    },
    "Noise_Pollution": {
        "department": "Enforcement",
        "templates": [
            "Loud construction noise from {loc} continues late into the night, disturbing sleep.",
            "A factory near {loc} runs generators all night causing noise pollution.",
            "Loudspeakers at events near {loc} exceed permitted decibel limits regularly.",
            "Traffic honking near {loc} school is a constant disturbance during class hours.",
            "Bars near {loc} play loud music past midnight despite complaints.",
        ],
    },
    "Public_Safety": {
        "department": "Enforcement / Police Liaison",
        "templates": [
            "An open manhole on {loc} has no barricade and is a serious accident risk.",
            "A loose electrical wire is hanging low near {loc}, posing an electrocution risk.",
            "The pedestrian crossing near {loc} school has no signal, kids cross a busy road unsafely.",
            "An abandoned, damaged building on {loc} looks unstable and could collapse anytime.",
            "There have been two accidents this month at the unmarked junction near {loc}.",
        ],
    },
    "Government_Services": {
        "department": "Administrative Services",
        "templates": [
            "My application submitted at {loc} office {dur} ago still shows no status update.",
            "I visited {loc} government office three times but the required certificate wasn't issued.",
            "The online portal for services at {loc} has been down for {dur}.",
            "No one at the {loc} office is able to explain why my pension application is delayed.",
            "I was asked for an undocumented extra fee at the {loc} municipal office.",
        ],
    },
}

LOCATIONS = [
    "Gandhipuram", "RS Puram", "Peelamedu", "Saibaba Colony", "Ukkadam",
    "Race Course Road", "Avinashi Road", "Town Hall area", "Singanallur",
    "Ganapathy", "Vadavalli", "Kovaipudur", "Ramanathapuram", "Sundarapuram",
    "the main bus stand", "the market street", "Sector 4", "Ward 12", "the school zone",
]

DURATIONS = [
    "3 days", "a week", "two weeks", "over a month", "several days",
    "10 days", "almost a month", "five days",
]

# Terms that mentors flagged as signaling genuine urgency in the source doc
URGENT_INJECTIONS = [
    " Someone could get seriously hurt if this isn't fixed soon.",
    " This is an emergency and needs immediate attention.",
    " A child was almost injured because of this yesterday.",
    " This poses an immediate danger to pedestrians and vehicles.",
]

def build_rows():
    rows = []
    for category, meta in CATEGORIES.items():
        for template in meta["templates"]:
            # generate several variants per template across locations/durations
            for loc in random.sample(LOCATIONS, 5):
                text = template.format(loc=loc, dur=random.choice(DURATIONS))
                # ~20% of rows get an urgency injection to create real signal
                # for the priority scorer to learn from
                is_urgent = random.random() < 0.2
                if is_urgent:
                    text += random.choice(URGENT_INJECTIONS)
                rows.append({
                    "complaint_text": text,
                    "category": category,
                    "department": meta["department"],
                    "urgent_flag": int(is_urgent),
                })
    random.shuffle(rows)
    return rows


if __name__ == "__main__":
    rows = build_rows()
    out_path = os.path.join(os.path.dirname(__file__), "civic_complaints.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["complaint_text", "category", "department", "urgent_flag"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_path}")
