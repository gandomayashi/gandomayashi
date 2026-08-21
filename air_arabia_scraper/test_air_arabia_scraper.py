"""Pytest suite for air_arabia_scraper.py.

Run from inside the air_arabia_scraper directory with:
    pytest test_air_arabia_scraper.py -v
"""

from bs4 import BeautifulSoup

from air_arabia_scraper import (
    _titles_match,
    clean_text,
    extract_review_table,
    extract_star_rating,
    generate_review_id,
    parse_review,
)

SAMPLE_HTML = """
<div id="anchor950510">
    <h2 class="text_header">Good value for money</h2>

    <div class="text_content" itemprop="reviewBody">
        &#9989; Trip Verified |   The flight was acceptable and departed
        on time.
    </div>

    <table class="review-ratings">
        <tr>
            <td class="review-rating-header type_of_traveller">
                Type Of Traveller
            </td>
            <td class="review-value">
                Solo Leisure
            </td>
        </tr>

        <tr>
            <td class="review-rating-header cabin_flown">
                Seat Type
            </td>
            <td class="review-value">
                Economy Class
            </td>
        </tr>

        <tr>
            <td class="review-rating-header date_flown">
                Date Flown
            </td>
            <td class="review-value">
                July 2026
            </td>
        </tr>

        <tr>
            <td class="review-rating-header seat_comfort">
                Seat Comfort
            </td>
            <td class="review-rating-stars stars">
                <span class="star fill"></span>
                <span class="star fill"></span>
                <span class="star fill"></span>
                <span class="star"></span>
                <span class="star"></span>
            </td>
        </tr>

        <tr>
            <td class="review-rating-header cabin_staff_service">
                Cabin Staff Service
            </td>
            <td class="review-rating-stars stars">
                <span class="star fill"></span>
                <span class="star fill"></span>
                <span class="star fill"></span>
                <span class="star fill"></span>
                <span class="star"></span>
            </td>
        </tr>

        <tr>
            <td class="review-rating-header food_and_beverages">
                Food &amp; Beverages
            </td>
            <td class="review-rating-stars stars">
                <span class="star fill"></span>
                <span class="star fill"></span>
                <span class="star"></span>
                <span class="star"></span>
                <span class="star"></span>
            </td>
        </tr>
    </table>
</div>
"""


def _get_review_element():
    """Parse SAMPLE_HTML and return the div[id^='anchor'] review element."""
    soup = BeautifulSoup(SAMPLE_HTML, "html.parser")
    return soup.select_one('div[id^="anchor"]')


def test_extract_description():
    review = _get_review_element()
    header = review.select_one("h2.text_header")
    description = clean_text(header.get_text(" ", strip=True))
    assert description == "Good value for money"


def test_extract_comment():
    review = _get_review_element()
    comment_element = review.select_one('div.text_content[itemprop="reviewBody"]')
    comment = clean_text(comment_element.get_text(" ", strip=True))
    assert "Trip Verified" in comment
    assert "flight was acceptable" in comment
    assert "  " not in comment


def test_star_count_three_of_five():
    review = _get_review_element()
    rows = review.select("table tr")
    seat_comfort_cell = None
    for row in rows:
        header_cell = row.select_one("td.review-rating-header")
        if header_cell and "seat comfort" in header_cell.get_text(" ", strip=True).casefold():
            seat_comfort_cell = row.find_all("td")[1]
    assert extract_star_rating(seat_comfort_cell) == 3


def test_extract_seat_comfort():
    review = _get_review_element()
    table_data = extract_review_table(review)
    assert table_data["Seat Comfort"] == 3


def test_extract_cabin_staff_service():
    review = _get_review_element()
    table_data = extract_review_table(review)
    assert table_data["Cabin Staff Service"] == 4


def test_extract_food_and_beverages():
    review = _get_review_element()
    table_data = extract_review_table(review)
    assert table_data["Food & Beverages"] == 2


def test_extract_type_of_traveller():
    review = _get_review_element()
    table_data = extract_review_table(review)
    assert table_data["Type Of Traveller"] == "Solo Leisure"


def test_extract_seat_type():
    review = _get_review_element()
    table_data = extract_review_table(review)
    assert table_data["Seat Type"] == "Economy Class"


def test_extract_date_flown():
    review = _get_review_element()
    table_data = extract_review_table(review)
    assert table_data["Date Flown"] == "July 2026"


def test_missing_indicator_returns_none():
    review = _get_review_element()
    table_data = extract_review_table(review)
    assert table_data["Inflight Entertainment"] is None
    assert table_data["Wifi & Connectivity"] is None
    assert table_data["Ground Service"] is None
    assert table_data["Value For Money"] is None


def test_generate_review_id_is_deterministic():
    first_id = generate_review_id("Good value for money", "The flight was acceptable.")
    second_id = generate_review_id("Good value for money", "The flight was acceptable.")
    assert first_id == second_id
    assert len(first_id) == 64


def test_generate_review_id_differs_for_different_input():
    first_id = generate_review_id("Description A", "Comment A")
    second_id = generate_review_id("Description B", "Comment B")
    assert first_id != second_id


def test_clean_text_collapses_whitespace():
    dirty = "  This   has\n\nextra   whitespace  \n and &amp; entities  "
    cleaned = clean_text(dirty)
    assert cleaned == "This has extra whitespace and & entities"


def test_clean_text_none_passthrough():
    assert clean_text(None) is None


def test_parse_review_end_to_end():
    review = _get_review_element()
    row = parse_review(review, page_number=1, page_url="https://example.com/page/1/")
    assert row is not None
    assert row["description"] == "Good value for money"
    assert row["seat_comfort"] == 3
    assert row["cabin_staff_service"] == 4
    assert row["food_and_beverages"] == 2
    assert row["inflight_entertainment"] is None
    assert row["type_of_traveller"] == "Solo Leisure"
    assert row["seat_type"] == "Economy Class"
    assert row["date_flown"] == "July 2026"
    assert row["page_number"] == 1
    assert row["source_url"] == "https://example.com/page/1/"
    assert len(row["review_id"]) == 64


def test_titles_match_identical():
    assert _titles_match("Air Arabia Customer Reviews - SKYTRAX", "Air Arabia Customer Reviews - SKYTRAX") is True


def test_titles_match_whitespace_case_insensitive():
    assert _titles_match("Air Arabia Customer Reviews - SKYTRAX", "  air arabia customer reviews - skytrax  ") is True


def test_titles_match_detects_different_airline():
    assert _titles_match("Air Arabia Customer Reviews - SKYTRAX", "Emirates Customer Reviews - SKYTRAX") is False


def test_titles_match_permissive_when_missing():
    assert _titles_match(None, "Emirates Customer Reviews - SKYTRAX") is True
    assert _titles_match("Air Arabia Customer Reviews - SKYTRAX", None) is True
    assert _titles_match(None, None) is True
