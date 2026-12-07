from ai_lab.faq import CATEGORIES, load_faqs


def test_every_faq_has_a_known_category():
    """A typo ("Pay", "payment") would make a filtered search silently miss it."""
    faqs = load_faqs()

    assert len(faqs) == 30
    assert [f.id for f in faqs if f.category not in CATEGORIES] == []


def test_every_category_is_used():
    assert {f.category for f in load_faqs()} == CATEGORIES
