import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from code_extraction_v2 import extract_code


class ExtractionTests(unittest.TestCase):
    def test_uniform_markdown_indent(self):
        r = extract_code('Example:\n   ```python\n   x=1\n   if x:\n       y=2\n   ```\n')
        self.assertEqual(r['code'], 'x=1\nif x:\n    y=2')
        self.assertEqual(r['dedented_blocks'], [0])

    def test_no_fix_for_invalid_python(self):
        self.assertEqual(extract_code('```python\nx=\n```')['code'], 'x=')

    def test_alternative_first_even_if_broken(self):
        r = extract_code('```python\nx=missing\n```\nAlternatively:\n```python\nx=1\n```')
        self.assertEqual(r['selected_blocks'], [0])

    def test_final_overrides_prior_example(self):
        r = extract_code('```python\nx=1\n```\n### Code Example\n```python\nx=2\n```')
        self.assertEqual(r['code'], 'x=2')

    def test_final_does_not_fall_back_on_syntax_error(self):
        r = extract_code('```python\nx=1\n```\nCorrected code:\n```python\nx=\n```')
        self.assertEqual(r['code'], 'x=')

    def test_dependent_complementary_blocks(self):
        r = extract_code('```python\nx=2\n```\nThen:\n```python\ny=x+1\n```')
        self.assertEqual(r['code'], 'x=2\n\ny=x+1')

    def test_conflicting_fragments_are_ambiguous(self):
        r = extract_code('```python\nx=1\n```\nNext:\n```python\nx=2\n```')
        self.assertEqual(r['extraction_status'], 'ambiguous_extraction')

    def test_quoted_input_is_not_executed(self):
        r = extract_code('The line:\n```python\nx=broken\n```\nUse:\n```python\nx=1\n```')
        self.assertEqual(r['selected_blocks'], [1])

    def test_replacement_is_a_solution(self):
        r = extract_code('Replace the old assignment with:\n```python\nx=1\n```')
        self.assertEqual(r['code'], 'x=1')

    def test_duplicates_ignore_comments(self):
        r = extract_code('```python\nx=1\n```\n```python\n# example\nx=1\n```')
        self.assertEqual(r['selected_blocks'], [0])

    def test_unclosed_python_is_not_completed(self):
        r = extract_code('```python\nx=1\n```\n```python\ny=2')
        self.assertEqual(r['extraction_status'], 'incomplete_code')
        self.assertIsNone(r['code'])

    def test_other_language_excluded(self):
        self.assertEqual(extract_code('```r\nx <- 1\n```')['extraction_status'], 'no_python')

    def test_optional_extension_does_not_replace_main(self):
        r = extract_code('```python\nx=1\n```\nIf you want labels:\n```python\ny=undefined\n```')
        self.assertEqual(r['code'], 'x=1')

    def test_tilde_fence(self):
        self.assertEqual(extract_code('~~~py\nx=1\n~~~')['code'], 'x=1')

    def test_geometric_line_is_not_quoted_input(self):
        r = extract_code("Here's the code to draw the line:\n```python\nx=1\n```")
        self.assertEqual(r['code'], 'x=1')

    def test_duplicate_final_example_keeps_final_role(self):
        r = extract_code('```python\nx=1\n```\nThen:\n```python\ny=2\n```\n### Code Example\n```python\ny=2\n```')
        self.assertEqual(r['selected_blocks'], [2])


if __name__ == '__main__':
    unittest.main()
