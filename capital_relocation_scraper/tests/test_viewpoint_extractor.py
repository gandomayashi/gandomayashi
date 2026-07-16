"""تست‌های طبقه‌بندی دیدگاه (نباید فقط بر اساس یک کلمه کلیدی انجام شود)."""
from __future__ import annotations

from extraction.viewpoint_extractor import classify_viewpoint


def test_negative_sentence_classified_as_opposed():
    result = classify_viewpoint("انتقال پایتخت امکان‌پذیر نیست و هزینه بالای این طرح توجیه اقتصادی ندارد.")
    assert result.category == "مخالف انتقال پایتخت"


def test_conditional_support_classified_correctly():
    result = classify_viewpoint(
        "انتقال پایتخت به شرط انجام مطالعات آمایش سرزمین می‌تواند مفید باشد و انتقال پایتخت ضروری است."
    )
    assert result.category == "موافق مشروط"


def test_decentralization_without_relocation():
    result = classify_viewpoint("به جای انتقال پایتخت باید تمرکززدایی جدی از تهران انجام شود.")
    assert result.category == "تأکید بر تمرکززدایی بدون انتقال پایتخت"


def test_admin_transfer_not_full_relocation():
    result = classify_viewpoint(
        "انتقال برخی وزارتخانه‌ها می‌تواند مفید باشد اما انتقال کامل پایتخت ضروری نیست."
    )
    assert result.category == "تأکید بر انتقال اداری، نه انتقال کامل"


def test_plain_support_sentence():
    result = classify_viewpoint("به دلیل تراکم جمعیت تهران، انتقال پایتخت ضروری است.")
    assert result.category == "موافق انتقال پایتخت"


def test_unrelated_text_is_unclear():
    result = classify_viewpoint("هوا امروز آفتابی است.")
    assert result.category == "نامشخص"
