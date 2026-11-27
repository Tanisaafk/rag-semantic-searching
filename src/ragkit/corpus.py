"""A small, self-contained knowledge base with labeled queries.

The domain is home coffee brewing. It is bundled so ``python -m ragkit.eval``
produces real retrieval metrics with no downloads. Each document covers a
distinct sub-topic (distinct vocabulary), and each labeled query names the one
document that answers it — the ground truth for Recall@k / MRR / hit-rate.

This is hand-written, not scraped, and intentionally kept to a size where a
reviewer can read the whole thing and verify the labels themselves.
"""

from __future__ import annotations

from .retriever import Document

CORPUS: list[Document] = [
    Document(
        "grind-size",
        "Grind size controls how fast water extracts flavor from coffee. A finer "
        "grind exposes more surface area and extracts faster, while a coarser "
        "grind extracts more slowly. Espresso needs a fine grind, pour over a "
        "medium grind, and French press a coarse grind. If your coffee tastes "
        "bitter, grind coarser; if it tastes sour and weak, grind finer.",
    ),
    Document(
        "water-temperature",
        "Water temperature strongly affects extraction. The recommended brewing "
        "range is between 195 and 205 degrees Fahrenheit, roughly 90 to 96 "
        "degrees Celsius. Water that is too hot scorches the grounds and adds "
        "bitterness; water that is too cool under-extracts and tastes flat and "
        "sour. Bring water to a boil and let it rest for about thirty seconds.",
    ),
    Document(
        "coffee-to-water-ratio",
        "The coffee-to-water ratio determines strength. A common starting point "
        "is a 1 to 16 ratio by weight, meaning one gram of coffee for every "
        "sixteen grams of water. Use a kitchen scale for consistency. For a "
        "stronger cup use 1 to 15; for a lighter cup use 1 to 17. Adjust to "
        "taste once your grind and temperature are dialed in.",
    ),
    Document(
        "espresso-basics",
        "Espresso is brewed by forcing hot water through finely ground coffee "
        "under about nine bars of pressure. A standard double shot uses roughly "
        "eighteen grams of coffee and yields about thirty-six grams of liquid in "
        "twenty-five to thirty seconds. A good shot has a reddish-brown crema on "
        "top. Tamp the grounds evenly and firmly before pulling the shot.",
    ),
    Document(
        "pour-over-method",
        "Pour over brewing drips hot water through a cone-shaped filter of "
        "medium-ground coffee. Start with a thirty-second bloom by pouring twice "
        "the coffee weight in water and letting it degas. Then pour in slow "
        "concentric circles, keeping the water level steady. The total brew time "
        "should be around three minutes for a single cup.",
    ),
    Document(
        "french-press-method",
        "The French press is a full-immersion method: coarse grounds steep "
        "directly in hot water, then a metal mesh plunger separates them. Steep "
        "for four minutes, then press the plunger down slowly. Because the metal "
        "filter lets oils through, French press coffee has a heavier, fuller "
        "body than paper-filtered methods.",
    ),
    Document(
        "storing-beans",
        "Store coffee beans in an airtight, opaque container at room temperature "
        "away from light, heat, and moisture. Do not keep beans in the fridge, "
        "where they absorb odors and condensation. Freezing is acceptable for "
        "long-term storage in sealed portions. Buy whole beans and grind them "
        "just before brewing to preserve aroma.",
    ),
    Document(
        "bean-freshness",
        "Coffee is freshest within two to four weeks of its roast date, not its "
        "purchase date. Freshly roasted beans release carbon dioxide, so let "
        "them rest for a few days after roasting before brewing. Stale beans lose "
        "aromatic oils and taste flat. Always check the roast date printed on the "
        "bag rather than a distant best-before date.",
    ),
    Document(
        "milk-frothing",
        "Frothing milk introduces steam to create microfoam for lattes and "
        "cappuccinos. Keep the steam wand tip just below the milk surface to pull "
        "in air, then submerge it to swirl and heat. Stop heating at about 150 "
        "degrees Fahrenheit. Whole milk froths most easily thanks to its fat and "
        "protein content; plant milks with added protein also work.",
    ),
    Document(
        "decaf-process",
        "Decaffeinated coffee has most of its caffeine removed before roasting. "
        "The Swiss Water Process uses only water and osmosis to strip caffeine "
        "without chemical solvents, preserving flavor. Other methods use carbon "
        "dioxide or solvents like methylene chloride. Decaf still contains a "
        "small amount of caffeine, typically a few milligrams per cup.",
    ),
    Document(
        "cleaning-equipment",
        "Clean brewing equipment prevents rancid oils and mineral scale from "
        "ruining flavor. Rinse the brewer after every use and deep-clean weekly "
        "with a coffee-specific detergent. Descale espresso machines and kettles "
        "monthly using a descaling solution or diluted citric acid to remove "
        "limescale buildup from hard water.",
    ),
    Document(
        "cold-brew-method",
        "Cold brew steeps coarse grounds in cold or room-temperature water for "
        "twelve to twenty-four hours, then filters out the grounds. The long, "
        "cool steep produces a smooth, low-acidity concentrate that you dilute "
        "with water or milk. Use a higher coffee-to-water ratio such as 1 to 8 "
        "because the concentrate is meant to be diluted before drinking.",
    ),
    Document(
        "roast-levels",
        "Roast level describes how long beans are roasted. Light roasts are "
        "acidic and preserve origin flavors like fruit and florals. Medium "
        "roasts balance acidity and body with caramel sweetness. Dark roasts "
        "taste bold, smoky, and bittersweet, with roast character dominating "
        "origin. Contrary to myth, lighter roasts actually retain slightly more "
        "caffeine by weight.",
    ),
    Document(
        "water-quality",
        "Water is about ninety-eight percent of a cup of coffee, so its mineral "
        "content matters. Aim for water with a moderate hardness around 150 parts "
        "per million of dissolved solids. Distilled or fully softened water "
        "extracts poorly and tastes flat, while very hard water causes scale and "
        "muted flavor. Filtered tap water is usually a good balance.",
    ),
    Document(
        "common-off-flavors",
        "Off-flavors point to specific problems. Bitterness usually means "
        "over-extraction from too fine a grind or water that is too hot. Sourness "
        "means under-extraction from too coarse a grind or water that is too "
        "cool. A papery taste comes from an unrinsed paper filter, and a rancid "
        "taste comes from stale beans or dirty equipment.",
    ),
    Document(
        "aeropress-method",
        "The AeroPress is a compact immersion-and-pressure brewer. Add fine to "
        "medium grounds, pour in hot water, stir, steep for about a minute, then "
        "press the plunger through a paper filter into your cup. It is forgiving, "
        "fast to clean, and portable, making it popular for travel and single "
        "servings.",
    ),
]


# Each query maps to the single document id that best answers it (ground truth).
LABELED_QUERIES: list[tuple[str, str]] = [
    ("What grind should I use for French press?", "grind-size"),
    ("How hot should the water be for brewing coffee?", "water-temperature"),
    ("How much coffee per gram of water should I use?", "coffee-to-water-ratio"),
    ("How many bars of pressure does an espresso shot need?", "espresso-basics"),
    ("How long should a pour over take and how do I bloom it?", "pour-over-method"),
    ("How long do I steep a French press before plunging?", "french-press-method"),
    ("Should I keep my coffee beans in the refrigerator?", "storing-beans"),
    ("How soon after the roast date is coffee freshest?", "bean-freshness"),
    ("How do I steam milk into microfoam for a latte?", "milk-frothing"),
    ("Is the Swiss Water Process chemical free for decaf?", "decaf-process"),
    ("How often should I descale my espresso machine?", "cleaning-equipment"),
    ("How long do I steep cold brew coffee?", "cold-brew-method"),
    ("Do light roasts have more caffeine than dark roasts?", "roast-levels"),
    ("What water hardness is best for making coffee?", "water-quality"),
    ("Why does my coffee taste bitter and burnt?", "common-off-flavors"),
    ("How do I brew with an AeroPress?", "aeropress-method"),
]
