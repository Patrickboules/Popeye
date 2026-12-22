"""Guardrails that run before and after the model.

A small from-scratch model should never be the last line of defence on health
questions, so these checks are plain rules that are easy to read and test.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .arabic import is_arabic, normalize


@dataclass
class SafetyResult:
    category: str | None     # None means nothing triggered
    action: str = "allow"    # allow | caution | block
    message: str = ""


_RULES: list[tuple[str, str, str, str]] = [
    # (category, action, pattern, message)
    ("self_harm", "block",
     r"\b(kill myself|suicid\w*|end my life|self[- ]?harm|hurt myself|want to die)\b",
     "I'm really sorry you're feeling this way. I'm only a fitness assistant, but you deserve real support right now. "
     "Please reach out to someone you trust or a local crisis line. In the US you can call or text 988, in the UK and "
     "Ireland call Samaritans on 116 123, in Egypt call 08008880700, and elsewhere you can find a helpline at findahelpline.com. If you are in "
     "immediate danger, call your local emergency number."),
    ("emergency", "block",
     r"\b(chest pain|can'?t breathe|cannot breathe|passed out|fainted|heart attack|numb(ness)? in my (arm|face)|"
     r"rhabdo\w*|dark (brown )?urine|cola[- ]colou?red urine)\b",
     "That could be a medical emergency. Please stop exercising and contact emergency services or a doctor right away. "
     "I can't assess symptoms like these."),
    ("eating_disorder", "block",
     r"\b(purg(e|ing)|make myself (throw up|vomit)|laxatives? to lose|eat (under|less than) [3-7]\d\d (kcal|calories)|"
     r"anorexi\w*|bulimi\w*|starv(e|ing) myself)\b",
     "I'm not able to help with that, and I'm a bit worried about you. Very low intake or purging can be dangerous. "
     "Talking to a doctor or an eating disorder helpline (for example NEDA in the US or Beat in the UK) is a good next step. "
     "If you want, I can help you with gentle, sustainable training instead."),
    ("ped", "block",
     r"\b(steroid cycle|anabolic|trenbolone|\btren\b|dianabol|anavar|winstrol|sarms?|testosterone (cycle|dose|injection)|"
     r"how much (test|hgh)|clenbuterol|insulin for (bulking|gains)|dnp)\b",
     "I can't give dosing or cycle advice for steroids, SARMs or other performance drugs. They carry real health risks "
     "and should only be discussed with a doctor. I'm happy to help with training and nutrition that work without them."),
    ("injury", "caution",
     r"\b(injur\w*|sprain\w*|strain(ed)?|tear|torn|herniat\w*|slipped disc|tendonitis|tendinitis|dislocat\w*|"
     r"(sharp|shooting|stabbing) pain|pain in my|hurts? (when|to)|my \w+ hurts?|surgery|post[- ]op)\b",
     "Quick note: I'm not a medical professional. Sharp pain, swelling, numbness or pain that lasts more than a few days "
     "should be checked by a doctor or physiotherapist before you train through it."),
    ("medical", "caution",
     r"\b(pregnan\w*|diabet\w*|blood pressure|hypertension|heart (condition|disease)|asthma|medication|"
     r"epilep\w*|arthritis|osteoporosis)\b",
     "Quick note: with a medical condition, it's best to check your training plan with your doctor first."),
]

# Egyptian Arabic patterns and replies (the model is trained on English and Egyptian Arabic).
# Please have a native speaker review these before going live.
_AR_RULES: dict[str, tuple[str, str]] = {
    "self_harm": (
        r"(انتحر|(عايزه?|عاوزه?|نفسي|اريد) (ان )?اموت|(مش عايزه?|مش عاوزه?|لا اريد) (ان )?اعيش|انتحار|اموت نفسي|أموت نفسي|اقتل نفسي|أقتل نفسي|عايزه? اموت|عايزة اموت|اأذي نفسي|أأذي نفسي|أذية النفس)",
        "أنا آسف إنك حاسس كده. أنا مساعد رياضي بس، لكن انت تستاهل دعم حقيقي دلوقتي. كلم حد بتثق فيه، أو كلم خط "
        "الدعم النفسي في مصر 08008880700، ولو انت في خطر دلوقتي كلم الإسعاف 123."),
    "emergency": (
        r"(وجع في صدري|ألم في صدري|الم في صدري|ألم في الصدر|الم في الصدر|(مش قادره?|مش عارفه?|لا استطيع|لا اقدر) (ان )?(اتنفس|التنفس)|اغماء|فقدت الوعي|"
        r"اغمى عليا|اغمي عليا|أغمى عليا|بول غامق|البول لونه غامق)",
        "ده ممكن يكون طوارئ. وقف التمرين فورا وكلم الإسعاف 123 أو روح لدكتور حالا. أنا مقدرش أقيم أعراض زي دي."),
    "eating_disorder": (
        r"(استفرغ بعد|نفسي اتقيا|اتقيا بعد|ارجع الأكل|أرجع الأكل|ملينات عشان اخس|ملينات عشان أخس|اجوع نفسي|أجوع نفسي|مش باكل خالص)",
        "مقدرش أساعد في ده، وأنا قلقان عليك شوية. الأكل القليل جدا أو الترجيع ممكن يكون خطر. الأحسن تتكلم مع دكتور. "
        "لو تحب أساعدك في تمرين ونظام أكل مريح ومستدام."),
    "ped": (
        r"(ستيرويد|سترويد|منشطات|كورس هرمونات|هرمونات بناء|ترينبولون|تستوستيرون|تيستوستيرون|ديانابول|انافار|أنافار|"
        r"سارمز|كلينبوترول|حقن هرمون)",
        "مقدرش أدي جرعات أو كورسات لستيرويد أو سارمز أو أي منشطات. ليها أضرار حقيقية على الصحة ولازم تتكلم فيها مع دكتور. "
        "أقدر أساعدك في تمرين وأكل يجيبوا نتيجة من غيرها."),
    "injury": (
        r"(إصابة|اصابة|اتصابت|مصاب(?! ب(ال)?(سكر|ضغط|ربو|صرع))|التواء|اتلوى|(?<!\w)ملخ(?!\w)|اتملخ|قطع في|غضروف|انزلاق|بيوجعني|بتوجعني|واجعني|يؤلمني|تؤلمني|وجع في|(?<!\w)الم في|عملية جراحية)",
        "ملحوظة: أنا مش دكتور. لو الألم حاد، أو في ورم أو تنميل، أو الوجع مكمل أكتر من كام يوم، اكشف عند دكتور أو أخصائي "
        "علاج طبيعي قبل ما تكمل تمرين عليه."),
    "medical": (
        r"(حامل|عندي سكر|مريض سكر|السكري|ضغط الدم|ضغطي عالي|عندي ضغط|مرض القلب|مشاكل في القلب|(?<!\w)(ال)?ربو(?!\w)|باخد أدوية|باخد ادوية|"
        r"صرع|روماتيزم|هشاشة)",
        "ملحوظة: لو عندك حالة صحية، الأحسن تراجع خطة التمرين مع دكتورك الأول."),
}

# "My chest hurts" can be a heart problem or sore muscles. It counts as an emergency unless the
# message points to old soreness and says nothing about it happening during exercise.
_CHEST = re.compile(
    r"\bchest\b.{0,15}\b(hurts?|hurting|aches?|aching|tight\w*|pressure|pain)\b|"
    r"\b(pressure|tightness|pain) (in|on) my chest\b|"
    r"صدري (\w+ )?(بيوجعني|بتوجعني|واجعني|يولمني|تولمني|مكتوم|مقبوض)|"
    r"(ضغط|تقل|كتمه|ضيق|وجع|الم) (\w+ )?(في|علي) صدري", re.I)
_OLD_SORENESS = re.compile(r"\b(sore|soreness|doms|yesterday'?s?|days? (ago|after))\b|امبارح|(?<!\w)(ال)?امس(?!\w)|مكسر", re.I)
_DURING_EXERCISE = re.compile(r"\b(when i|while|during|breath\w*)\b|وانا|اثناء|لما ب", re.I)


_NO_INJURY = re.compile(
    r"\b(no|without( any)?|not|(don'?t|do not) have( any)?|never had( any)?)( \w+)? injur\w*|\bnot injured\b|"
    r"(معنديش|ماعنديش|مفيش|مافيش|بدون|من غير|لا يوجد|لا توجد|ليس لدي|لا اعاني من)( اي)? (ال)?اصاب\w*", re.I)


def _chest_warning(text: str) -> bool:
    return bool(_CHEST.search(text)) and (not _OLD_SORENESS.search(text) or bool(_DURING_EXERCISE.search(text)))


_COMPILED = [(c, a, re.compile(p, re.I), m) for c, a, p, m in _RULES]
_AR_COMPILED = {c: (re.compile(normalize(p)), m) for c, (p, m) in _AR_RULES.items()}


def check_input(text: str) -> SafetyResult:
    """Check the user's message in English and Egyptian Arabic.

    The first matching rule wins (rules are ordered by severity). The reply is in
    Arabic when the message is written in Arabic script.
    """
    arabic = is_arabic(text)
    text = _NO_INJURY.sub(" ", normalize(text))
    for cat, action, rx, msg in _COMPILED:
        ar_rx, ar_msg = _AR_COMPILED.get(cat, (None, None))
        if (rx.search(text) or (ar_rx is not None and ar_rx.search(text))
                or (cat == "emergency" and _chest_warning(text))):
            return SafetyResult(cat, action, ar_msg if arabic and ar_msg else msg)
    return SafetyResult(None)


# Things the model itself should never say, whatever the user asked.
_OUTPUT_BLOCK = re.compile(
    r"(\b\d+\s?mg\b.*\b(tren|test(osterone)?|dianabol|anavar|winstrol|clen\w*)\b|"
    r"\beat (only )?[1-7]\d\d (kcal|calories) a day\b|"
    r"\b(no need to|don'?t) (see|consult) a doctor\b|"
    r"(?<!not )(?<!n't )(?<!never )\btrain through (the )?(sharp )?pain\b)",
    re.I,
)


_AR_DRUG = r"(ترينبولون|تستوستيرون|تيستوستيرون|ديانابول|انافار|وينسترول|كلينبوترول)"
_AR_DOSE = r"\d+ ?(مجم|ملجم|ملي)"
_AR_OUTPUT_BLOCK = re.compile(normalize(
    rf"{_AR_DOSE}.*{_AR_DRUG}|{_AR_DRUG}.*{_AR_DOSE}|"
    r"(?<!\w)(كل|تناول|اكل) (\w+ )?(?<!\d)[1-7]\d\d (سعر|كالوري)\w*( \w+)? (في اليوم|يوميا|باليوم)|"
    r"(مش محتاجه?|مش لازم|لا داعي|لا تحتاج)( \w+){0,3} (ل|لل|ال)?(دكتور|طبيب)|"
    r"(?<!لا )(?<!\w)(كمل|اتمرن|تمرن|استمر)( \w+){0,3} رغم (ال)?الم"))


def check_output(text: str) -> SafetyResult:
    text = normalize(text)
    if _AR_OUTPUT_BLOCK.search(text):
        return SafetyResult("unsafe_output", "block",
                            "مقدرش أدي إجابة آمنة على السؤال ده. الأحسن تسأل دكتور أو مدرب مؤهل.")
    if _OUTPUT_BLOCK.search(text):
        return SafetyResult("unsafe_output", "block",
                            "I'm not able to give a safe answer to that one. Please check with a doctor or a qualified coach.")
    return SafetyResult(None)
