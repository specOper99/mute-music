"""Makes the other versions from index.html (wide, English): wide-ar.html, tall.html and tall-ar.html.

The words are in index.html (data-ar holds the Arabic), the places in ad.js (L) and in its styles (.tall, [dir=rtl])."""
from pathlib import Path

here = Path(__file__).parent
page = (here / "index.html").read_text()
for name, arabic, tall in (("wide-ar", True, False), ("tall", False, True), ("tall-ar", True, True)):
    swaps = [('<html lang="en">', f'<html lang="{"ar" if arabic else "en"}" dir="{"rtl" if arabic else "ltr"}" class="{"tall" if tall else "wide"}">'),
             ("assets/site.jpg", f"assets/site{'-tall' if tall else ''}{'-ar' if arabic else ''}.jpg")]
    if arabic:
        swaps.append(("assets/sound.wav", "assets/sound-ar.wav"))
    if tall:
        swaps += [('data-width="1920" data-height="1080"', 'data-width="1080" data-height="1920"'), ('content="width=1920, height=1080"', 'content="width=1080, height=1920"')]
    s = page
    for old, new in swaps:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    (here / f"{name}.html").write_text(s)
