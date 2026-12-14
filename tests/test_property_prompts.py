"""Regression checks for the API's lightweight property mapper."""
import unittest

from MatterChat_code.property_specs import match_property_spec, zh_to_en_prompt


class PropertyPrompts(unittest.TestCase):
    def assert_property(self, question, expected):
        prompt, mapped = zh_to_en_prompt(question)
        self.assertTrue(mapped)
        self.assertEqual(match_property_spec(prompt).key, expected)

    def test_bandgap_type(self):
        for text in ("这是直接带隙吗？", "该材料有间接带隙吗？", "直接还是间接带隙？",
                     "Is this a direct bandgap?", "Indirect band gap?"):
            with self.subTest(text=text):
                self.assert_property(text, "direct_bandgap")

    def test_bandgap_value(self):
        for text in ("带隙是多少？", "band gap", "What is the bandgap?"):
            with self.subTest(text=text):
                self.assert_property(text, "bandgap")

    def test_other_properties(self):
        self.assert_property("标准形成能", "formation_energy")
        self.assert_property("晶格热导率", "thermal_conductivity")
        self.assert_property("有磁性吗？", "is_magnetic")

    def test_unrecognized_question(self):
        self.assertEqual(zh_to_en_prompt(" 其他问题 "), ("其他问题", False))
        self.assertEqual(zh_to_en_prompt(" other "), ("other", True))
