"""Everything the app says, in English and in Arabic, and how an answer looks on the page.

The English answers are those of `oralcls.safety`. The Arabic ones say the same. Needs neither
gradio nor torch, so the words are tested without them.
"""

from __future__ import annotations

from collections.abc import Mapping
from html import escape

import numpy as np

from oralcls.constants import CLASS_INFO, CODE_TO_INDEX, MALIGNANT_INDICES
from oralcls.safety import ADVICE, NHS, WORDS, Words

PROJECT = "https://github.com/MahmoudOsama20/mouth-photo-check"
LANGUAGES = ("en", "ar")
DIRECTION = {"en": "ltr", "ar": "rtl"}

# --- the page ---------------------------------------------------------------------------------

PAGE: dict[str, dict[str, str]] = {
    "en": {
        "other language": "العربية",
        "title": "Mouth photo check",
        "what for": "For a photo with a sore, a patch or a lump on it, in the mouth or on the "
        "lips. The app says what it could be and when to see a dentist.",
        "not a diagnosis": "This is not a diagnosis. The app makes mistakes and misses cancer. See "
        "a dentist or a doctor about a sore that lasts longer than 3 weeks, a lump, or a red or "
        "white patch, whatever the app says.",
        "demo": "This is a research demo, not a medical service. It can't replace a dentist or a "
        "doctor.",
        "privacy": "Your photo is deleted after 15 minutes at the latest. It is not kept or sent "
        "on.",
        "privacy online": "Your photo goes to a computer at Hugging Face, where this app runs. It "
        "is deleted there after 15 minutes at the latest. It is not kept or sent on.",
        "project": "How this app was built and tested",
        "tips": "Take it from close up. Make sure that it is sharp. Use good light.",
        "take": "Take a photo",
        "choose": "Choose a photo",
        "examples": "Or try one of these",
        "credits": "Photos from Wikimedia Commons, made smaller:",
        "tap": "Tap on the sore, the patch or the lump",
        "why tap": "So the app knows that there is something to see. It still looks at the whole "
        "photo.",
        "answer": "Show the answer",
        "nothing": "I can't see one",
        "again": "Start again with another photo",
        "could be": "What else could it be?",
        "could be note": "How the app divides 100% between the diseases that it knows. It knows "
        "only these 7, and counts the two kinds of cancer together.",
        "heatmap": "What did the app look at?",
        "heatmap note": "What is still in colour is what the app used, not where a disease is.",
        "how good": "How often is the app right?",
        "strange": "This doesn't look like a mouth to me. If it is one, the answer counts.",
        "more": "Read more",
        "shows": "The photographer says that this photo shows: {name}.",
        "or": " or ",
        "comma": ", ",
        "Public domain": "public domain",
    },
    "ar": {
        "other language": "English",
        "title": "فحص صورة الفم",
        "what for": "لصورة فيها قرحة أو بقعة أو كتلة، داخل الفم أو على الشفاه. يخبرك التطبيق بما "
        "قد تكون، ومتى تذهب إلى طبيب الأسنان.",
        "not a diagnosis": "هذا ليس تشخيصًا. التطبيق يخطئ، وقد لا ينتبه إلى السرطان. اذهب إلى طبيب "
        "أسنان أو طبيب إذا استمرت قرحة أكثر من 3 أسابيع، أو وجدت كتلة أو بقعة حمراء أو بيضاء، مهما "
        "قال التطبيق.",
        "demo": "هذا تطبيق تجريبي لأغراض البحث وليس خدمة طبية، ولا يغني عن طبيب الأسنان أو الطبيب.",
        "privacy": "تُحذف صورتك خلال 15 دقيقة على الأكثر، ولا نحتفظ بها ولا نرسلها إلى أحد.",
        "privacy online": "تذهب صورتك إلى حاسوب لدى Hugging Face يعمل عليه هذا التطبيق، وتُحذف منه "
        "خلال 15 دقيقة على الأكثر، ولا نحتفظ بها ولا نرسلها إلى أحد.",
        "project": "كيف صُنع هذا التطبيق وكيف اختُبر (بالإنجليزية)",
        "tips": "صوّر من قريب. تأكد أن الصورة واضحة. استخدم إضاءة جيدة.",
        "take": "التقط صورة",
        "choose": "اختر صورة",
        "examples": "أو جرّب واحدة من هذه الصور",
        "credits": "صور من Wikimedia Commons بعد تصغيرها:",
        "tap": "اضغط على مكان القرحة أو البقعة أو الكتلة",
        "why tap": "ليعرف التطبيق أن في الصورة شيئًا يُرى. وهو يفحص الصورة كلها على أي حال.",
        "answer": "أظهر الإجابة",
        "nothing": "لا أرى شيئًا",
        "again": "ابدأ من جديد بصورة أخرى",
        "could be": "ماذا قد تكون أيضًا؟",
        "could be note": "هكذا يوزّع التطبيق 100% على الأمراض التي يعرفها. هو لا يعرف إلا هذه "
        "الأمراض السبعة، ويحسب نوعي السرطان معًا.",
        "heatmap": "على ماذا اعتمد التطبيق؟",
        "heatmap note": "الجزء الذي بقي ملوّنًا هو ما اعتمد عليه التطبيق، وليس مكان المرض.",
        "how good": "كم مرة تكون إجابته صحيحة؟",
        "strange": "لا تبدو لي هذه صورة فم. إذا كانت كذلك فالإجابة سارية.",
        "more": "اقرأ المزيد (بالإنجليزية)",
        "shows": "يقول المصوّر إن هذه الصورة تُظهر: {name}.",
        "or": " أو ",
        "comma": "، ",
        "Public domain": "ملكية عامة",
    },
}

# What can go wrong with a file, see `oralcls.app.open_photo`.
PROBLEMS: dict[str, dict[str, str]] = {
    "en": {
        "not a photo": "This file is not a photo that the app can open. Please choose a JPG, PNG "
        "or WebP file.",
        "heic": "This photo has the format HEIC of the iPhone, which the app can't open. Take a "
        "photo right here, or save it as JPG first.",
        "broken": "This photo is damaged or incomplete. Please choose another one.",
        "too large": "This photo is too large. Please choose one with less than 25 MB and 100 "
        "megapixels.",
        "gone": "Your photo has been deleted, because it was here for a while. Please add it "
        "again.",
        "failed": "Something went wrong, and there is no answer. Please try again.",
    },
    "ar": {
        "not a photo": "هذا الملف ليس صورة يستطيع التطبيق فتحها. اختر ملف JPG أو PNG أو WebP.",
        "heic": "هذه الصورة بصيغة HEIC الخاصة بالآيفون، ولا يستطيع التطبيق فتحها. التقط صورة من "
        "هنا مباشرة، أو احفظها بصيغة JPG أولًا.",
        "broken": "هذه الصورة تالفة أو غير مكتملة. اختر صورة أخرى.",
        "too large": "هذه الصورة كبيرة جدًا. اختر صورة أقل من 25 ميجابايت و100 ميجابكسل.",
        "gone": "حُذفت صورتك لأنها بقيت هنا لفترة. أضفها من جديد.",
        "failed": "حدث خطأ ولم تظهر إجابة. حاول مرة أخرى.",
    },
}

# From reports/safety.md: our own photos (402 people), and the healthy people in SMART-OM.
HOW_GOOD: dict[str, tuple[str, ...]] = {
    "en": (
        "When it names a disease, it is right about 8 out of 10 times. For 1 in 5 people it says "
        "that it isn't sure.",
        "Its cancer alarm caught about 2 out of 3 people with cancer. It misses the others.",
        "The alarm also went off for about 1 in 5 healthy people, so it is often a false alarm.",
        "The first two numbers come from photos like those that it learned from. With a photo from "
        "your phone it may do worse.",
    ),
    "ar": (
        "عندما يذكر اسم مرض يكون على صواب في نحو 8 مرات من كل 10. ومع شخص من كل 5 يقول إنه غير "
        "متأكد.",
        "إنذار السرطان انتبه إلى نحو شخصين من كل 3 مصابين بالسرطان، ولم ينتبه إلى الباقين.",
        "وظهر الإنذار أيضًا عند نحو شخص سليم من كل 5، فهو كثيرًا ما يكون إنذارًا خاطئًا.",
        "أول رقمين من صور تشبه التي تعلّم منها. وقد يكون أداؤه أضعف مع صورة من هاتفك.",
    ),
}

# --- the answers ------------------------------------------------------------------------------

CANCER = {"en": "cancer", "ar": "سرطان"}
NAMES: dict[str, dict[str, str]] = {
    "en": {info.code: info.in_a_sentence for info in CLASS_INFO},
    "ar": {
        "CaS": "قرحة قلاعية",
        "CoS": "قرحة البرد (الهربس)",
        "Gum": "التهاب الفم واللثة",
        "MC": "سرطان الفم",
        "OC": "سرطان الفم",
        "OLP": "الحزاز المسطح الفموي",
        "OT": "فطريات الفم",
    },
}
NOTHING_SEEN = "nothing seen"  # the answer for people who can't see a sore, not from the model
ANSWERS: dict[str, dict[str, Words]] = {
    "en": {
        **WORDS,
        **ADVICE,
        NOTHING_SEEN: Words(
            "The app can't help with this photo",
            "It can't tell whether a mouth is healthy. It needs something that you can see. See a "
            "dentist or a doctor about a sore that lasts longer than 3 weeks, a lump, a red or "
            "white patch, or pain that doesn't go away.",
            NHS + "mouth-cancer/symptoms/",
        ),
    },
    "ar": {
        "no mouth": Words("التقط صورة أخرى من فضلك", "لا تبدو هذه صورة فم أو شفاه."),
        "blurry": Words(
            "التقط الصورة مرة أخرى من فضلك",
            "الصورة غير واضحة. اضغط على مكان القرحة على شاشة الكاميرا، وثبّت الهاتف.",
        ),
        "cancer": Words(
            "اذهب إلى طبيب أسنان أو طبيب قريبًا",
            "يرى التطبيق في هذه الصورة شيئًا يشبه السرطان. كثيرًا ما يكون هذا إنذارًا خاطئًا، لكن "
            "يجب أن يفحصه طبيب.",
            WORDS["cancer"].source,
        ),
        "no sore": Words(
            "لا أرى قرحة في هذه الصورة",
            "هذا لا يعني أنها غير موجودة. إذا كنت تراها أو تشعر بها فالتقط صورة من مسافة أقرب. "
            "اذهب إلى طبيب أسنان أو طبيب إذا استمرت قرحة أكثر من 3 أسابيع، أو وجدت كتلة أو بقعة "
            "حمراء أو بيضاء.",
            WORDS["no sore"].source,
        ),
        "not sure": Words("لست متأكدًا ما هذا", "اعرضه على طبيب أسنان أو طبيب."),
        "CaS": Words(
            "تبدو مثل قرحة قلاعية",
            "معظم القرح القلاعية تلتئم وحدها خلال أسبوع أو أسبوعين. اذهب إلى طبيب أسنان أو طبيب "
            "إذا استمرت أكثر من 3 أسابيع، أو نزفت، أو زاد ألمها واحمرارها، أو كانت مختلفة عما "
            "أصابك من قبل.",
            ADVICE["CaS"].source,
        ),
        "CoS": Words(
            "تبدو مثل قرحة البرد (الهربس)",
            "معظم قرح البرد تلتئم وحدها خلال 10 أيام، وهي معدية. اذهب إلى طبيب إذا لم تبدأ في "
            "الالتئام خلال هذه المدة، أو كانت كبيرة جدًا أو مؤلمة جدًا، أو كانت لثتك متورمة أيضًا، "
            "أو كانت مناعتك ضعيفة.",
            ADVICE["CoS"].source,
        ),
        "Gum": Words(
            "تبدو مثل التهاب الفم واللثة، وهو عدوى تصيب الفم واللثة",
            "كثيرًا ما يتحسن خلال أسبوعين أو 3 أسابيع. اذهب إلى طبيب أسنان أو طبيب إذا أصابتك حمى "
            "أو شعرت بالمرض، أو تورّم فمك، أو ساءت القرح أو استمرت أكثر من 3 أسابيع.",
            ADVICE["Gum"].source,
        ),
        "OLP": Words(
            "تبدو مثل الحزاز المسطح الفموي. اذهب إلى طبيب أسنان أو طبيب",
            "الطبيب يستطيع أن يعرف هل هو الحزاز المسطح. أحيانًا يخلط هذا التطبيق بينه وبين السرطان.",
            ADVICE["OLP"].source,
        ),
        "OT": Words(
            "تبدو مثل فطريات الفم",
            "يستطيع الصيدلي أن يساعدك. اذهب إلى طبيب إذا لم تتحسن بعد أسبوع من العلاج، أو كان "
            "البلع صعبًا أو مؤلمًا، أو كانت مناعتك ضعيفة، أو كان المصاب رضيعًا عمره أقل من 4 أشهر.",
            ADVICE["OT"].source,
        ),
        NOTHING_SEEN: Words(
            "لا يستطيع التطبيق أن يساعد في هذه الصورة",
            "لا يمكنه أن يحكم هل الفم سليم، فهو يحتاج إلى شيء تراه أنت. اذهب إلى طبيب أسنان أو "
            "طبيب إذا استمرت قرحة أكثر من 3 أسابيع، أو وجدت كتلة أو بقعة حمراء أو بيضاء، أو كان "
            "هناك ألم لا يزول.",
            WORDS["cancer"].source,
        ),
    },
}
SHOWS_MORE = ("cancer", "not sure", "answer")  # the outcomes with other diseases and a heatmap


def shares(chances: np.ndarray, language: str) -> list[tuple[str, float]]:
    """The diseases with their probabilities, the likeliest first. Both kinds of cancer are one."""
    rows = [(CANCER[language], float(chances[list(MALIGNANT_INDICES)].sum()))]
    for code, i in CODE_TO_INDEX.items():
        if i not in MALIGNANT_INDICES:
            rows.append((NAMES[language][code], float(chances[i])))
    return sorted(rows, key=lambda row: -row[1])


def could_be(chances: np.ndarray, language: str, at_least: float = 0.15) -> str:
    """The same as `oralcls.safety.could_be`, in both languages."""
    names = []
    for i in np.argsort(-chances, kind="stable"):
        info = CLASS_INFO[i]
        name = CANCER[language] if info.malignant else NAMES[language][info.code]
        if name not in names and (chances[i] >= at_least or not names):
            names.append(name)
    words = PAGE[language]
    if len(names) == 1:
        return names[0]
    return words["or"].join([words["comma"].join(names[:-1]), names[-1]])


def words_for(outcome: str, chances: np.ndarray | None, language: str) -> Words:
    """What the app says. The English words are those of `oralcls.safety.words_for`."""
    if outcome == "answer":
        return ANSWERS[language][CLASS_INFO[int(chances.argmax())].code]
    words = ANSWERS[language][outcome]
    if outcome == "not sure":
        start = {"en": "It could be {}. ", "ar": "قد تكون: {}. "}[language]
        text = start.format(could_be(chances, language)) + words.text
        return Words(words.title, text, words.source)
    return words


# --- as HTML ----------------------------------------------------------------------------------


def block(inside: str, language: str, kind: str = "") -> str:
    """A part of the page, written from left to right or from right to left."""
    direction = DIRECTION[language]
    return f'<div class="words {kind}" lang="{language}" dir="{direction}">{inside}</div>'


def link(page: str, text: str) -> str:
    return f'<a href="{escape(page)}" target="_blank" rel="noopener">{escape(text)}</a>'


def answer_html(
    outcome: str,
    chances: np.ndarray | None,
    language: str,
    strange: bool = False,
    shows: str | None = None,
) -> str:
    """The card with the answer. The title comes first, remarks come below the advice.

    `strange` adds that the photo doesn't look like a mouth. `shows` is the class of an example.
    """
    page, words = PAGE[language], words_for(outcome, chances, language)
    parts = [f"<h2>{escape(words.title)}</h2>", f"<p>{escape(words.text)}</p>"]
    if words.source:
        parts.append(f"<p>{link(words.source, page['more'])}</p>")
    if strange:
        parts.append(f'<p class="remark">{escape(page["strange"])}</p>')
    if shows:
        name = page["shows"].format(name=NAMES[language][shows])
        parts.append(f'<p class="remark">{escape(name)}</p>')
    return block("".join(parts), language, "card alarm" if outcome == "cancer" else "card")


def percent(share: float) -> str:
    return "<1%" if share < 0.01 else f"{share:.0%}"


def shares_html(chances: np.ndarray, language: str) -> str:
    rows = "".join(
        f"<tr><td>{escape(name)}</td><td>"
        f'<span class="bar" style="width:{share:.0%}"></span></td>'
        f'<td><bdi dir="ltr">{escape(percent(share))}</bdi></td></tr>'
        for name, share in shares(chances, language)
    )
    note = escape(PAGE[language]["could be note"])
    return block(f"<table>{rows}</table><p>{note}</p>", language)


def how_good_html(language: str) -> str:
    items = "".join(f"<li>{escape(line)}</li>" for line in HOW_GOOD[language])
    return block(f"<ul>{items}</ul>", language)


def bottom_html(language: str, online: bool = False) -> str:
    """The small print. A page on the internet has to say where a photo goes."""
    page = PAGE[language]
    privacy = page["privacy online" if online else "privacy"]
    lines = [escape(page["not a diagnosis"]), escape(privacy), link(PROJECT, page["project"])]
    return block("".join(f"<p>{line}</p>" for line in lines), language, "small")


def credits_html(examples: list[Mapping[str, str]], language: str) -> str:
    parts = []
    for example in examples:
        licence = escape(PAGE[language].get(example["licence"], example["licence"]))
        if "licence_page" in example:
            licence = link(example["licence_page"], example["licence"])
        author = link(example["page"], example["author"])
        comma = PAGE[language]["comma"]
        parts.append(f"<li><bdi>{author}</bdi>{comma}<bdi>{licence}</bdi></li>")
    text = f"{escape(PAGE[language]['credits'])}<ol>{''.join(parts)}</ol>"
    return block(text, language, "small")
