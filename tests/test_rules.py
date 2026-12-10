from mind_check import rules


def test_marker_and_color():
  m = rules.new_marker()
  assert m.startswith("strands-") and len(m) == 16
  assert rules.pick_color() in rules.COLORS
  assert rules.memory_title(m) == f"Strands MIND check {m}"
  assert rules.find_color_near_marker(rules.memory_content(m, "teal"), m) == "teal"


def test_find_color_ignores_other_memories():
  text = "Favorite color is crimson. ... Strands MIND check strands-1 says the color is jade."
  assert rules.find_color_near_marker(text, "strands-1") == "jade"
  assert rules.find_color_near_marker("crimson only", "strands-1") is None
  assert rules.find_color_near_marker("", "strands-1") is None


def test_find_color_respects_window():
  text = "strands-1 " + "x" * 500 + " teal"
  assert rules.find_color_near_marker(text, "strands-1", window=100) is None
  assert rules.find_color_near_marker(text, "strands-1", window=600) == "teal"


def test_extract_ids_dedupes_in_order():
  a = "644664ea-9f69-4273-aa20-e4feeba2d49f"
  b = "908f4ce2-4f80-4715-aad0-855496e240f0"
  assert rules.extract_ids(f"{a} {b} {a.upper()}") == [a, b]
  assert rules.extract_ids("") == []


def test_id_for_marker_picks_hit_with_marker():
  a = "644664ea-9f69-4273-aa20-e4feeba2d49f"
  b = "908f4ce2-4f80-4715-aad0-855496e240f0"
  text = f'[{{"id": "{a}", "title": "other"}}, {{"id": "{b}", "title": "Strands MIND check strands-9"}}]'
  assert rules.id_for_marker(text, "strands-9") == b
  assert rules.id_for_marker(f"strands-9 then {a}", "strands-9") == a
  assert rules.id_for_marker("no ids", "strands-9") is None


def test_evaluate():
  assert rules.evaluate("teal", "It is teal.", ["mind_query"])[0]
  assert not rules.evaluate("teal", "It is teal.", [])[0]
  assert not rules.evaluate("teal", "It is jade.", ["mind_query"])[0]
  assert not rules.evaluate("teal", "teal or jade", ["mind_query"])[0]
  assert not rules.evaluate("teal", "", ["mind_query"])[0]
