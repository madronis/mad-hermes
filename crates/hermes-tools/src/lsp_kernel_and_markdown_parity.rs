//! Kernel PATH completion, background checkpoints, LSP URIs, Unicode completions, and diffs.
//!
//! This module ports pure invariants around managed PATH propagation into the
//! execute-code kernel, notify flags persisted in process checkpoints, URI
//! percent-decoding and drive-case preservation, NFD/NFC `@` completion,
//! unified-diff header detection, artifacts Markdown destination parsing, and
//! Matrix mention stripping that preserves pasted code indentation.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

/// Canonical decompositions of precomposed Latin, Greek, and Cyrillic characters.
///
/// Sorted by source scalar so [`canonical_decompose`] can binary-search the table.
const DECOMPOSITIONS: &[(char, &str)] = &[
    ('\u{C0}', "\u{41}\u{300}"),
    ('\u{C1}', "\u{41}\u{301}"),
    ('\u{C2}', "\u{41}\u{302}"),
    ('\u{C3}', "\u{41}\u{303}"),
    ('\u{C4}', "\u{41}\u{308}"),
    ('\u{C5}', "\u{41}\u{30A}"),
    ('\u{C7}', "\u{43}\u{327}"),
    ('\u{C8}', "\u{45}\u{300}"),
    ('\u{C9}', "\u{45}\u{301}"),
    ('\u{CA}', "\u{45}\u{302}"),
    ('\u{CB}', "\u{45}\u{308}"),
    ('\u{CC}', "\u{49}\u{300}"),
    ('\u{CD}', "\u{49}\u{301}"),
    ('\u{CE}', "\u{49}\u{302}"),
    ('\u{CF}', "\u{49}\u{308}"),
    ('\u{D1}', "\u{4E}\u{303}"),
    ('\u{D2}', "\u{4F}\u{300}"),
    ('\u{D3}', "\u{4F}\u{301}"),
    ('\u{D4}', "\u{4F}\u{302}"),
    ('\u{D5}', "\u{4F}\u{303}"),
    ('\u{D6}', "\u{4F}\u{308}"),
    ('\u{D9}', "\u{55}\u{300}"),
    ('\u{DA}', "\u{55}\u{301}"),
    ('\u{DB}', "\u{55}\u{302}"),
    ('\u{DC}', "\u{55}\u{308}"),
    ('\u{DD}', "\u{59}\u{301}"),
    ('\u{E0}', "\u{61}\u{300}"),
    ('\u{E1}', "\u{61}\u{301}"),
    ('\u{E2}', "\u{61}\u{302}"),
    ('\u{E3}', "\u{61}\u{303}"),
    ('\u{E4}', "\u{61}\u{308}"),
    ('\u{E5}', "\u{61}\u{30A}"),
    ('\u{E7}', "\u{63}\u{327}"),
    ('\u{E8}', "\u{65}\u{300}"),
    ('\u{E9}', "\u{65}\u{301}"),
    ('\u{EA}', "\u{65}\u{302}"),
    ('\u{EB}', "\u{65}\u{308}"),
    ('\u{EC}', "\u{69}\u{300}"),
    ('\u{ED}', "\u{69}\u{301}"),
    ('\u{EE}', "\u{69}\u{302}"),
    ('\u{EF}', "\u{69}\u{308}"),
    ('\u{F1}', "\u{6E}\u{303}"),
    ('\u{F2}', "\u{6F}\u{300}"),
    ('\u{F3}', "\u{6F}\u{301}"),
    ('\u{F4}', "\u{6F}\u{302}"),
    ('\u{F5}', "\u{6F}\u{303}"),
    ('\u{F6}', "\u{6F}\u{308}"),
    ('\u{F9}', "\u{75}\u{300}"),
    ('\u{FA}', "\u{75}\u{301}"),
    ('\u{FB}', "\u{75}\u{302}"),
    ('\u{FC}', "\u{75}\u{308}"),
    ('\u{FD}', "\u{79}\u{301}"),
    ('\u{FF}', "\u{79}\u{308}"),
    ('\u{100}', "\u{41}\u{304}"),
    ('\u{101}', "\u{61}\u{304}"),
    ('\u{102}', "\u{41}\u{306}"),
    ('\u{103}', "\u{61}\u{306}"),
    ('\u{104}', "\u{41}\u{328}"),
    ('\u{105}', "\u{61}\u{328}"),
    ('\u{106}', "\u{43}\u{301}"),
    ('\u{107}', "\u{63}\u{301}"),
    ('\u{108}', "\u{43}\u{302}"),
    ('\u{109}', "\u{63}\u{302}"),
    ('\u{10A}', "\u{43}\u{307}"),
    ('\u{10B}', "\u{63}\u{307}"),
    ('\u{10C}', "\u{43}\u{30C}"),
    ('\u{10D}', "\u{63}\u{30C}"),
    ('\u{10E}', "\u{44}\u{30C}"),
    ('\u{10F}', "\u{64}\u{30C}"),
    ('\u{112}', "\u{45}\u{304}"),
    ('\u{113}', "\u{65}\u{304}"),
    ('\u{114}', "\u{45}\u{306}"),
    ('\u{115}', "\u{65}\u{306}"),
    ('\u{116}', "\u{45}\u{307}"),
    ('\u{117}', "\u{65}\u{307}"),
    ('\u{118}', "\u{45}\u{328}"),
    ('\u{119}', "\u{65}\u{328}"),
    ('\u{11A}', "\u{45}\u{30C}"),
    ('\u{11B}', "\u{65}\u{30C}"),
    ('\u{11C}', "\u{47}\u{302}"),
    ('\u{11D}', "\u{67}\u{302}"),
    ('\u{11E}', "\u{47}\u{306}"),
    ('\u{11F}', "\u{67}\u{306}"),
    ('\u{120}', "\u{47}\u{307}"),
    ('\u{121}', "\u{67}\u{307}"),
    ('\u{122}', "\u{47}\u{327}"),
    ('\u{123}', "\u{67}\u{327}"),
    ('\u{124}', "\u{48}\u{302}"),
    ('\u{125}', "\u{68}\u{302}"),
    ('\u{128}', "\u{49}\u{303}"),
    ('\u{129}', "\u{69}\u{303}"),
    ('\u{12A}', "\u{49}\u{304}"),
    ('\u{12B}', "\u{69}\u{304}"),
    ('\u{12C}', "\u{49}\u{306}"),
    ('\u{12D}', "\u{69}\u{306}"),
    ('\u{12E}', "\u{49}\u{328}"),
    ('\u{12F}', "\u{69}\u{328}"),
    ('\u{130}', "\u{49}\u{307}"),
    ('\u{134}', "\u{4A}\u{302}"),
    ('\u{135}', "\u{6A}\u{302}"),
    ('\u{136}', "\u{4B}\u{327}"),
    ('\u{137}', "\u{6B}\u{327}"),
    ('\u{139}', "\u{4C}\u{301}"),
    ('\u{13A}', "\u{6C}\u{301}"),
    ('\u{13B}', "\u{4C}\u{327}"),
    ('\u{13C}', "\u{6C}\u{327}"),
    ('\u{13D}', "\u{4C}\u{30C}"),
    ('\u{13E}', "\u{6C}\u{30C}"),
    ('\u{143}', "\u{4E}\u{301}"),
    ('\u{144}', "\u{6E}\u{301}"),
    ('\u{145}', "\u{4E}\u{327}"),
    ('\u{146}', "\u{6E}\u{327}"),
    ('\u{147}', "\u{4E}\u{30C}"),
    ('\u{148}', "\u{6E}\u{30C}"),
    ('\u{14C}', "\u{4F}\u{304}"),
    ('\u{14D}', "\u{6F}\u{304}"),
    ('\u{14E}', "\u{4F}\u{306}"),
    ('\u{14F}', "\u{6F}\u{306}"),
    ('\u{150}', "\u{4F}\u{30B}"),
    ('\u{151}', "\u{6F}\u{30B}"),
    ('\u{154}', "\u{52}\u{301}"),
    ('\u{155}', "\u{72}\u{301}"),
    ('\u{156}', "\u{52}\u{327}"),
    ('\u{157}', "\u{72}\u{327}"),
    ('\u{158}', "\u{52}\u{30C}"),
    ('\u{159}', "\u{72}\u{30C}"),
    ('\u{15A}', "\u{53}\u{301}"),
    ('\u{15B}', "\u{73}\u{301}"),
    ('\u{15C}', "\u{53}\u{302}"),
    ('\u{15D}', "\u{73}\u{302}"),
    ('\u{15E}', "\u{53}\u{327}"),
    ('\u{15F}', "\u{73}\u{327}"),
    ('\u{160}', "\u{53}\u{30C}"),
    ('\u{161}', "\u{73}\u{30C}"),
    ('\u{162}', "\u{54}\u{327}"),
    ('\u{163}', "\u{74}\u{327}"),
    ('\u{164}', "\u{54}\u{30C}"),
    ('\u{165}', "\u{74}\u{30C}"),
    ('\u{168}', "\u{55}\u{303}"),
    ('\u{169}', "\u{75}\u{303}"),
    ('\u{16A}', "\u{55}\u{304}"),
    ('\u{16B}', "\u{75}\u{304}"),
    ('\u{16C}', "\u{55}\u{306}"),
    ('\u{16D}', "\u{75}\u{306}"),
    ('\u{16E}', "\u{55}\u{30A}"),
    ('\u{16F}', "\u{75}\u{30A}"),
    ('\u{170}', "\u{55}\u{30B}"),
    ('\u{171}', "\u{75}\u{30B}"),
    ('\u{172}', "\u{55}\u{328}"),
    ('\u{173}', "\u{75}\u{328}"),
    ('\u{174}', "\u{57}\u{302}"),
    ('\u{175}', "\u{77}\u{302}"),
    ('\u{176}', "\u{59}\u{302}"),
    ('\u{177}', "\u{79}\u{302}"),
    ('\u{178}', "\u{59}\u{308}"),
    ('\u{179}', "\u{5A}\u{301}"),
    ('\u{17A}', "\u{7A}\u{301}"),
    ('\u{17B}', "\u{5A}\u{307}"),
    ('\u{17C}', "\u{7A}\u{307}"),
    ('\u{17D}', "\u{5A}\u{30C}"),
    ('\u{17E}', "\u{7A}\u{30C}"),
    ('\u{1A0}', "\u{4F}\u{31B}"),
    ('\u{1A1}', "\u{6F}\u{31B}"),
    ('\u{1AF}', "\u{55}\u{31B}"),
    ('\u{1B0}', "\u{75}\u{31B}"),
    ('\u{1CD}', "\u{41}\u{30C}"),
    ('\u{1CE}', "\u{61}\u{30C}"),
    ('\u{1CF}', "\u{49}\u{30C}"),
    ('\u{1D0}', "\u{69}\u{30C}"),
    ('\u{1D1}', "\u{4F}\u{30C}"),
    ('\u{1D2}', "\u{6F}\u{30C}"),
    ('\u{1D3}', "\u{55}\u{30C}"),
    ('\u{1D4}', "\u{75}\u{30C}"),
    ('\u{1D5}', "\u{55}\u{308}\u{304}"),
    ('\u{1D6}', "\u{75}\u{308}\u{304}"),
    ('\u{1D7}', "\u{55}\u{308}\u{301}"),
    ('\u{1D8}', "\u{75}\u{308}\u{301}"),
    ('\u{1D9}', "\u{55}\u{308}\u{30C}"),
    ('\u{1DA}', "\u{75}\u{308}\u{30C}"),
    ('\u{1DB}', "\u{55}\u{308}\u{300}"),
    ('\u{1DC}', "\u{75}\u{308}\u{300}"),
    ('\u{1DE}', "\u{41}\u{308}\u{304}"),
    ('\u{1DF}', "\u{61}\u{308}\u{304}"),
    ('\u{1E0}', "\u{41}\u{307}\u{304}"),
    ('\u{1E1}', "\u{61}\u{307}\u{304}"),
    ('\u{1E2}', "\u{C6}\u{304}"),
    ('\u{1E3}', "\u{E6}\u{304}"),
    ('\u{1E6}', "\u{47}\u{30C}"),
    ('\u{1E7}', "\u{67}\u{30C}"),
    ('\u{1E8}', "\u{4B}\u{30C}"),
    ('\u{1E9}', "\u{6B}\u{30C}"),
    ('\u{1EA}', "\u{4F}\u{328}"),
    ('\u{1EB}', "\u{6F}\u{328}"),
    ('\u{1EC}', "\u{4F}\u{328}\u{304}"),
    ('\u{1ED}', "\u{6F}\u{328}\u{304}"),
    ('\u{1EE}', "\u{1B7}\u{30C}"),
    ('\u{1EF}', "\u{292}\u{30C}"),
    ('\u{1F0}', "\u{6A}\u{30C}"),
    ('\u{1F4}', "\u{47}\u{301}"),
    ('\u{1F5}', "\u{67}\u{301}"),
    ('\u{1F8}', "\u{4E}\u{300}"),
    ('\u{1F9}', "\u{6E}\u{300}"),
    ('\u{1FA}', "\u{41}\u{30A}\u{301}"),
    ('\u{1FB}', "\u{61}\u{30A}\u{301}"),
    ('\u{1FC}', "\u{C6}\u{301}"),
    ('\u{1FD}', "\u{E6}\u{301}"),
    ('\u{1FE}', "\u{D8}\u{301}"),
    ('\u{1FF}', "\u{F8}\u{301}"),
    ('\u{200}', "\u{41}\u{30F}"),
    ('\u{201}', "\u{61}\u{30F}"),
    ('\u{202}', "\u{41}\u{311}"),
    ('\u{203}', "\u{61}\u{311}"),
    ('\u{204}', "\u{45}\u{30F}"),
    ('\u{205}', "\u{65}\u{30F}"),
    ('\u{206}', "\u{45}\u{311}"),
    ('\u{207}', "\u{65}\u{311}"),
    ('\u{208}', "\u{49}\u{30F}"),
    ('\u{209}', "\u{69}\u{30F}"),
    ('\u{20A}', "\u{49}\u{311}"),
    ('\u{20B}', "\u{69}\u{311}"),
    ('\u{20C}', "\u{4F}\u{30F}"),
    ('\u{20D}', "\u{6F}\u{30F}"),
    ('\u{20E}', "\u{4F}\u{311}"),
    ('\u{20F}', "\u{6F}\u{311}"),
    ('\u{210}', "\u{52}\u{30F}"),
    ('\u{211}', "\u{72}\u{30F}"),
    ('\u{212}', "\u{52}\u{311}"),
    ('\u{213}', "\u{72}\u{311}"),
    ('\u{214}', "\u{55}\u{30F}"),
    ('\u{215}', "\u{75}\u{30F}"),
    ('\u{216}', "\u{55}\u{311}"),
    ('\u{217}', "\u{75}\u{311}"),
    ('\u{218}', "\u{53}\u{326}"),
    ('\u{219}', "\u{73}\u{326}"),
    ('\u{21A}', "\u{54}\u{326}"),
    ('\u{21B}', "\u{74}\u{326}"),
    ('\u{21E}', "\u{48}\u{30C}"),
    ('\u{21F}', "\u{68}\u{30C}"),
    ('\u{226}', "\u{41}\u{307}"),
    ('\u{227}', "\u{61}\u{307}"),
    ('\u{228}', "\u{45}\u{327}"),
    ('\u{229}', "\u{65}\u{327}"),
    ('\u{22A}', "\u{4F}\u{308}\u{304}"),
    ('\u{22B}', "\u{6F}\u{308}\u{304}"),
    ('\u{22C}', "\u{4F}\u{303}\u{304}"),
    ('\u{22D}', "\u{6F}\u{303}\u{304}"),
    ('\u{22E}', "\u{4F}\u{307}"),
    ('\u{22F}', "\u{6F}\u{307}"),
    ('\u{230}', "\u{4F}\u{307}\u{304}"),
    ('\u{231}', "\u{6F}\u{307}\u{304}"),
    ('\u{232}', "\u{59}\u{304}"),
    ('\u{233}', "\u{79}\u{304}"),
    ('\u{374}', "\u{2B9}"),
    ('\u{386}', "\u{391}\u{301}"),
    ('\u{388}', "\u{395}\u{301}"),
    ('\u{389}', "\u{397}\u{301}"),
    ('\u{38A}', "\u{399}\u{301}"),
    ('\u{38C}', "\u{39F}\u{301}"),
    ('\u{38E}', "\u{3A5}\u{301}"),
    ('\u{38F}', "\u{3A9}\u{301}"),
    ('\u{390}', "\u{3B9}\u{308}\u{301}"),
    ('\u{3AA}', "\u{399}\u{308}"),
    ('\u{3AB}', "\u{3A5}\u{308}"),
    ('\u{3AC}', "\u{3B1}\u{301}"),
    ('\u{3AD}', "\u{3B5}\u{301}"),
    ('\u{3AE}', "\u{3B7}\u{301}"),
    ('\u{3AF}', "\u{3B9}\u{301}"),
    ('\u{3B0}', "\u{3C5}\u{308}\u{301}"),
    ('\u{3CA}', "\u{3B9}\u{308}"),
    ('\u{3CB}', "\u{3C5}\u{308}"),
    ('\u{3CC}', "\u{3BF}\u{301}"),
    ('\u{3CD}', "\u{3C5}\u{301}"),
    ('\u{3CE}', "\u{3C9}\u{301}"),
    ('\u{3D3}', "\u{3D2}\u{301}"),
    ('\u{3D4}', "\u{3D2}\u{308}"),
    ('\u{400}', "\u{415}\u{300}"),
    ('\u{401}', "\u{415}\u{308}"),
    ('\u{403}', "\u{413}\u{301}"),
    ('\u{407}', "\u{406}\u{308}"),
    ('\u{40C}', "\u{41A}\u{301}"),
    ('\u{40D}', "\u{418}\u{300}"),
    ('\u{40E}', "\u{423}\u{306}"),
    ('\u{419}', "\u{418}\u{306}"),
    ('\u{439}', "\u{438}\u{306}"),
    ('\u{450}', "\u{435}\u{300}"),
    ('\u{451}', "\u{435}\u{308}"),
    ('\u{453}', "\u{433}\u{301}"),
    ('\u{457}', "\u{456}\u{308}"),
    ('\u{45C}', "\u{43A}\u{301}"),
    ('\u{45D}', "\u{438}\u{300}"),
    ('\u{45E}', "\u{443}\u{306}"),
    ('\u{476}', "\u{474}\u{30F}"),
    ('\u{477}', "\u{475}\u{30F}"),
    ('\u{4C1}', "\u{416}\u{306}"),
    ('\u{4C2}', "\u{436}\u{306}"),
    ('\u{4D0}', "\u{410}\u{306}"),
    ('\u{4D1}', "\u{430}\u{306}"),
    ('\u{4D2}', "\u{410}\u{308}"),
    ('\u{4D3}', "\u{430}\u{308}"),
    ('\u{4D6}', "\u{415}\u{306}"),
    ('\u{4D7}', "\u{435}\u{306}"),
    ('\u{4DA}', "\u{4D8}\u{308}"),
    ('\u{4DB}', "\u{4D9}\u{308}"),
    ('\u{4DC}', "\u{416}\u{308}"),
    ('\u{4DD}', "\u{436}\u{308}"),
    ('\u{4DE}', "\u{417}\u{308}"),
    ('\u{4DF}', "\u{437}\u{308}"),
    ('\u{4E2}', "\u{418}\u{304}"),
    ('\u{4E3}', "\u{438}\u{304}"),
    ('\u{4E4}', "\u{418}\u{308}"),
    ('\u{4E5}', "\u{438}\u{308}"),
    ('\u{4E6}', "\u{41E}\u{308}"),
    ('\u{4E7}', "\u{43E}\u{308}"),
    ('\u{4EA}', "\u{4E8}\u{308}"),
    ('\u{4EB}', "\u{4E9}\u{308}"),
    ('\u{4EC}', "\u{42D}\u{308}"),
    ('\u{4ED}', "\u{44D}\u{308}"),
    ('\u{4EE}', "\u{423}\u{304}"),
    ('\u{4EF}', "\u{443}\u{304}"),
    ('\u{4F0}', "\u{423}\u{308}"),
    ('\u{4F1}', "\u{443}\u{308}"),
    ('\u{4F2}', "\u{423}\u{30B}"),
    ('\u{4F3}', "\u{443}\u{30B}"),
    ('\u{4F4}', "\u{427}\u{308}"),
    ('\u{4F5}', "\u{447}\u{308}"),
    ('\u{4F8}', "\u{42B}\u{308}"),
    ('\u{4F9}', "\u{44B}\u{308}"),
    ('\u{1E00}', "\u{41}\u{325}"),
    ('\u{1E01}', "\u{61}\u{325}"),
    ('\u{1E02}', "\u{42}\u{307}"),
    ('\u{1E03}', "\u{62}\u{307}"),
    ('\u{1E04}', "\u{42}\u{323}"),
    ('\u{1E05}', "\u{62}\u{323}"),
    ('\u{1E06}', "\u{42}\u{331}"),
    ('\u{1E07}', "\u{62}\u{331}"),
    ('\u{1E08}', "\u{43}\u{327}\u{301}"),
    ('\u{1E09}', "\u{63}\u{327}\u{301}"),
    ('\u{1E0A}', "\u{44}\u{307}"),
    ('\u{1E0B}', "\u{64}\u{307}"),
    ('\u{1E0C}', "\u{44}\u{323}"),
    ('\u{1E0D}', "\u{64}\u{323}"),
    ('\u{1E0E}', "\u{44}\u{331}"),
    ('\u{1E0F}', "\u{64}\u{331}"),
    ('\u{1E10}', "\u{44}\u{327}"),
    ('\u{1E11}', "\u{64}\u{327}"),
    ('\u{1E12}', "\u{44}\u{32D}"),
    ('\u{1E13}', "\u{64}\u{32D}"),
    ('\u{1E14}', "\u{45}\u{304}\u{300}"),
    ('\u{1E15}', "\u{65}\u{304}\u{300}"),
    ('\u{1E16}', "\u{45}\u{304}\u{301}"),
    ('\u{1E17}', "\u{65}\u{304}\u{301}"),
    ('\u{1E18}', "\u{45}\u{32D}"),
    ('\u{1E19}', "\u{65}\u{32D}"),
    ('\u{1E1A}', "\u{45}\u{330}"),
    ('\u{1E1B}', "\u{65}\u{330}"),
    ('\u{1E1C}', "\u{45}\u{327}\u{306}"),
    ('\u{1E1D}', "\u{65}\u{327}\u{306}"),
    ('\u{1E1E}', "\u{46}\u{307}"),
    ('\u{1E1F}', "\u{66}\u{307}"),
    ('\u{1E20}', "\u{47}\u{304}"),
    ('\u{1E21}', "\u{67}\u{304}"),
    ('\u{1E22}', "\u{48}\u{307}"),
    ('\u{1E23}', "\u{68}\u{307}"),
    ('\u{1E24}', "\u{48}\u{323}"),
    ('\u{1E25}', "\u{68}\u{323}"),
    ('\u{1E26}', "\u{48}\u{308}"),
    ('\u{1E27}', "\u{68}\u{308}"),
    ('\u{1E28}', "\u{48}\u{327}"),
    ('\u{1E29}', "\u{68}\u{327}"),
    ('\u{1E2A}', "\u{48}\u{32E}"),
    ('\u{1E2B}', "\u{68}\u{32E}"),
    ('\u{1E2C}', "\u{49}\u{330}"),
    ('\u{1E2D}', "\u{69}\u{330}"),
    ('\u{1E2E}', "\u{49}\u{308}\u{301}"),
    ('\u{1E2F}', "\u{69}\u{308}\u{301}"),
    ('\u{1E30}', "\u{4B}\u{301}"),
    ('\u{1E31}', "\u{6B}\u{301}"),
    ('\u{1E32}', "\u{4B}\u{323}"),
    ('\u{1E33}', "\u{6B}\u{323}"),
    ('\u{1E34}', "\u{4B}\u{331}"),
    ('\u{1E35}', "\u{6B}\u{331}"),
    ('\u{1E36}', "\u{4C}\u{323}"),
    ('\u{1E37}', "\u{6C}\u{323}"),
    ('\u{1E38}', "\u{4C}\u{323}\u{304}"),
    ('\u{1E39}', "\u{6C}\u{323}\u{304}"),
    ('\u{1E3A}', "\u{4C}\u{331}"),
    ('\u{1E3B}', "\u{6C}\u{331}"),
    ('\u{1E3C}', "\u{4C}\u{32D}"),
    ('\u{1E3D}', "\u{6C}\u{32D}"),
    ('\u{1E3E}', "\u{4D}\u{301}"),
    ('\u{1E3F}', "\u{6D}\u{301}"),
    ('\u{1E40}', "\u{4D}\u{307}"),
    ('\u{1E41}', "\u{6D}\u{307}"),
    ('\u{1E42}', "\u{4D}\u{323}"),
    ('\u{1E43}', "\u{6D}\u{323}"),
    ('\u{1E44}', "\u{4E}\u{307}"),
    ('\u{1E45}', "\u{6E}\u{307}"),
    ('\u{1E46}', "\u{4E}\u{323}"),
    ('\u{1E47}', "\u{6E}\u{323}"),
    ('\u{1E48}', "\u{4E}\u{331}"),
    ('\u{1E49}', "\u{6E}\u{331}"),
    ('\u{1E4A}', "\u{4E}\u{32D}"),
    ('\u{1E4B}', "\u{6E}\u{32D}"),
    ('\u{1E4C}', "\u{4F}\u{303}\u{301}"),
    ('\u{1E4D}', "\u{6F}\u{303}\u{301}"),
    ('\u{1E4E}', "\u{4F}\u{303}\u{308}"),
    ('\u{1E4F}', "\u{6F}\u{303}\u{308}"),
    ('\u{1E50}', "\u{4F}\u{304}\u{300}"),
    ('\u{1E51}', "\u{6F}\u{304}\u{300}"),
    ('\u{1E52}', "\u{4F}\u{304}\u{301}"),
    ('\u{1E53}', "\u{6F}\u{304}\u{301}"),
    ('\u{1E54}', "\u{50}\u{301}"),
    ('\u{1E55}', "\u{70}\u{301}"),
    ('\u{1E56}', "\u{50}\u{307}"),
    ('\u{1E57}', "\u{70}\u{307}"),
    ('\u{1E58}', "\u{52}\u{307}"),
    ('\u{1E59}', "\u{72}\u{307}"),
    ('\u{1E5A}', "\u{52}\u{323}"),
    ('\u{1E5B}', "\u{72}\u{323}"),
    ('\u{1E5C}', "\u{52}\u{323}\u{304}"),
    ('\u{1E5D}', "\u{72}\u{323}\u{304}"),
    ('\u{1E5E}', "\u{52}\u{331}"),
    ('\u{1E5F}', "\u{72}\u{331}"),
    ('\u{1E60}', "\u{53}\u{307}"),
    ('\u{1E61}', "\u{73}\u{307}"),
    ('\u{1E62}', "\u{53}\u{323}"),
    ('\u{1E63}', "\u{73}\u{323}"),
    ('\u{1E64}', "\u{53}\u{301}\u{307}"),
    ('\u{1E65}', "\u{73}\u{301}\u{307}"),
    ('\u{1E66}', "\u{53}\u{30C}\u{307}"),
    ('\u{1E67}', "\u{73}\u{30C}\u{307}"),
    ('\u{1E68}', "\u{53}\u{323}\u{307}"),
    ('\u{1E69}', "\u{73}\u{323}\u{307}"),
    ('\u{1E6A}', "\u{54}\u{307}"),
    ('\u{1E6B}', "\u{74}\u{307}"),
    ('\u{1E6C}', "\u{54}\u{323}"),
    ('\u{1E6D}', "\u{74}\u{323}"),
    ('\u{1E6E}', "\u{54}\u{331}"),
    ('\u{1E6F}', "\u{74}\u{331}"),
    ('\u{1E70}', "\u{54}\u{32D}"),
    ('\u{1E71}', "\u{74}\u{32D}"),
    ('\u{1E72}', "\u{55}\u{324}"),
    ('\u{1E73}', "\u{75}\u{324}"),
    ('\u{1E74}', "\u{55}\u{330}"),
    ('\u{1E75}', "\u{75}\u{330}"),
    ('\u{1E76}', "\u{55}\u{32D}"),
    ('\u{1E77}', "\u{75}\u{32D}"),
    ('\u{1E78}', "\u{55}\u{303}\u{301}"),
    ('\u{1E79}', "\u{75}\u{303}\u{301}"),
    ('\u{1E7A}', "\u{55}\u{304}\u{308}"),
    ('\u{1E7B}', "\u{75}\u{304}\u{308}"),
    ('\u{1E7C}', "\u{56}\u{303}"),
    ('\u{1E7D}', "\u{76}\u{303}"),
    ('\u{1E7E}', "\u{56}\u{323}"),
    ('\u{1E7F}', "\u{76}\u{323}"),
    ('\u{1E80}', "\u{57}\u{300}"),
    ('\u{1E81}', "\u{77}\u{300}"),
    ('\u{1E82}', "\u{57}\u{301}"),
    ('\u{1E83}', "\u{77}\u{301}"),
    ('\u{1E84}', "\u{57}\u{308}"),
    ('\u{1E85}', "\u{77}\u{308}"),
    ('\u{1E86}', "\u{57}\u{307}"),
    ('\u{1E87}', "\u{77}\u{307}"),
    ('\u{1E88}', "\u{57}\u{323}"),
    ('\u{1E89}', "\u{77}\u{323}"),
    ('\u{1E8A}', "\u{58}\u{307}"),
    ('\u{1E8B}', "\u{78}\u{307}"),
    ('\u{1E8C}', "\u{58}\u{308}"),
    ('\u{1E8D}', "\u{78}\u{308}"),
    ('\u{1E8E}', "\u{59}\u{307}"),
    ('\u{1E8F}', "\u{79}\u{307}"),
    ('\u{1E90}', "\u{5A}\u{302}"),
    ('\u{1E91}', "\u{7A}\u{302}"),
    ('\u{1E92}', "\u{5A}\u{323}"),
    ('\u{1E93}', "\u{7A}\u{323}"),
    ('\u{1E94}', "\u{5A}\u{331}"),
    ('\u{1E95}', "\u{7A}\u{331}"),
    ('\u{1E96}', "\u{68}\u{331}"),
    ('\u{1E97}', "\u{74}\u{308}"),
    ('\u{1E98}', "\u{77}\u{30A}"),
    ('\u{1E99}', "\u{79}\u{30A}"),
    ('\u{1E9B}', "\u{17F}\u{307}"),
    ('\u{1EA0}', "\u{41}\u{323}"),
    ('\u{1EA1}', "\u{61}\u{323}"),
    ('\u{1EA2}', "\u{41}\u{309}"),
    ('\u{1EA3}', "\u{61}\u{309}"),
    ('\u{1EA4}', "\u{41}\u{302}\u{301}"),
    ('\u{1EA5}', "\u{61}\u{302}\u{301}"),
    ('\u{1EA6}', "\u{41}\u{302}\u{300}"),
    ('\u{1EA7}', "\u{61}\u{302}\u{300}"),
    ('\u{1EA8}', "\u{41}\u{302}\u{309}"),
    ('\u{1EA9}', "\u{61}\u{302}\u{309}"),
    ('\u{1EAA}', "\u{41}\u{302}\u{303}"),
    ('\u{1EAB}', "\u{61}\u{302}\u{303}"),
    ('\u{1EAC}', "\u{41}\u{323}\u{302}"),
    ('\u{1EAD}', "\u{61}\u{323}\u{302}"),
    ('\u{1EAE}', "\u{41}\u{306}\u{301}"),
    ('\u{1EAF}', "\u{61}\u{306}\u{301}"),
    ('\u{1EB0}', "\u{41}\u{306}\u{300}"),
    ('\u{1EB1}', "\u{61}\u{306}\u{300}"),
    ('\u{1EB2}', "\u{41}\u{306}\u{309}"),
    ('\u{1EB3}', "\u{61}\u{306}\u{309}"),
    ('\u{1EB4}', "\u{41}\u{306}\u{303}"),
    ('\u{1EB5}', "\u{61}\u{306}\u{303}"),
    ('\u{1EB6}', "\u{41}\u{323}\u{306}"),
    ('\u{1EB7}', "\u{61}\u{323}\u{306}"),
    ('\u{1EB8}', "\u{45}\u{323}"),
    ('\u{1EB9}', "\u{65}\u{323}"),
    ('\u{1EBA}', "\u{45}\u{309}"),
    ('\u{1EBB}', "\u{65}\u{309}"),
    ('\u{1EBC}', "\u{45}\u{303}"),
    ('\u{1EBD}', "\u{65}\u{303}"),
    ('\u{1EBE}', "\u{45}\u{302}\u{301}"),
    ('\u{1EBF}', "\u{65}\u{302}\u{301}"),
    ('\u{1EC0}', "\u{45}\u{302}\u{300}"),
    ('\u{1EC1}', "\u{65}\u{302}\u{300}"),
    ('\u{1EC2}', "\u{45}\u{302}\u{309}"),
    ('\u{1EC3}', "\u{65}\u{302}\u{309}"),
    ('\u{1EC4}', "\u{45}\u{302}\u{303}"),
    ('\u{1EC5}', "\u{65}\u{302}\u{303}"),
    ('\u{1EC6}', "\u{45}\u{323}\u{302}"),
    ('\u{1EC7}', "\u{65}\u{323}\u{302}"),
    ('\u{1EC8}', "\u{49}\u{309}"),
    ('\u{1EC9}', "\u{69}\u{309}"),
    ('\u{1ECA}', "\u{49}\u{323}"),
    ('\u{1ECB}', "\u{69}\u{323}"),
    ('\u{1ECC}', "\u{4F}\u{323}"),
    ('\u{1ECD}', "\u{6F}\u{323}"),
    ('\u{1ECE}', "\u{4F}\u{309}"),
    ('\u{1ECF}', "\u{6F}\u{309}"),
    ('\u{1ED0}', "\u{4F}\u{302}\u{301}"),
    ('\u{1ED1}', "\u{6F}\u{302}\u{301}"),
    ('\u{1ED2}', "\u{4F}\u{302}\u{300}"),
    ('\u{1ED3}', "\u{6F}\u{302}\u{300}"),
    ('\u{1ED4}', "\u{4F}\u{302}\u{309}"),
    ('\u{1ED5}', "\u{6F}\u{302}\u{309}"),
    ('\u{1ED6}', "\u{4F}\u{302}\u{303}"),
    ('\u{1ED7}', "\u{6F}\u{302}\u{303}"),
    ('\u{1ED8}', "\u{4F}\u{323}\u{302}"),
    ('\u{1ED9}', "\u{6F}\u{323}\u{302}"),
    ('\u{1EDA}', "\u{4F}\u{31B}\u{301}"),
    ('\u{1EDB}', "\u{6F}\u{31B}\u{301}"),
    ('\u{1EDC}', "\u{4F}\u{31B}\u{300}"),
    ('\u{1EDD}', "\u{6F}\u{31B}\u{300}"),
    ('\u{1EDE}', "\u{4F}\u{31B}\u{309}"),
    ('\u{1EDF}', "\u{6F}\u{31B}\u{309}"),
    ('\u{1EE0}', "\u{4F}\u{31B}\u{303}"),
    ('\u{1EE1}', "\u{6F}\u{31B}\u{303}"),
    ('\u{1EE2}', "\u{4F}\u{31B}\u{323}"),
    ('\u{1EE3}', "\u{6F}\u{31B}\u{323}"),
    ('\u{1EE4}', "\u{55}\u{323}"),
    ('\u{1EE5}', "\u{75}\u{323}"),
    ('\u{1EE6}', "\u{55}\u{309}"),
    ('\u{1EE7}', "\u{75}\u{309}"),
    ('\u{1EE8}', "\u{55}\u{31B}\u{301}"),
    ('\u{1EE9}', "\u{75}\u{31B}\u{301}"),
    ('\u{1EEA}', "\u{55}\u{31B}\u{300}"),
    ('\u{1EEB}', "\u{75}\u{31B}\u{300}"),
    ('\u{1EEC}', "\u{55}\u{31B}\u{309}"),
    ('\u{1EED}', "\u{75}\u{31B}\u{309}"),
    ('\u{1EEE}', "\u{55}\u{31B}\u{303}"),
    ('\u{1EEF}', "\u{75}\u{31B}\u{303}"),
    ('\u{1EF0}', "\u{55}\u{31B}\u{323}"),
    ('\u{1EF1}', "\u{75}\u{31B}\u{323}"),
    ('\u{1EF2}', "\u{59}\u{300}"),
    ('\u{1EF3}', "\u{79}\u{300}"),
    ('\u{1EF4}', "\u{59}\u{323}"),
    ('\u{1EF5}', "\u{79}\u{323}"),
    ('\u{1EF6}', "\u{59}\u{309}"),
    ('\u{1EF7}', "\u{79}\u{309}"),
    ('\u{1EF8}', "\u{59}\u{303}"),
    ('\u{1EF9}', "\u{79}\u{303}"),
    ('\u{1F00}', "\u{3B1}\u{313}"),
    ('\u{1F01}', "\u{3B1}\u{314}"),
    ('\u{1F02}', "\u{3B1}\u{313}\u{300}"),
    ('\u{1F03}', "\u{3B1}\u{314}\u{300}"),
    ('\u{1F04}', "\u{3B1}\u{313}\u{301}"),
    ('\u{1F05}', "\u{3B1}\u{314}\u{301}"),
    ('\u{1F06}', "\u{3B1}\u{313}\u{342}"),
    ('\u{1F07}', "\u{3B1}\u{314}\u{342}"),
    ('\u{1F08}', "\u{391}\u{313}"),
    ('\u{1F09}', "\u{391}\u{314}"),
    ('\u{1F0A}', "\u{391}\u{313}\u{300}"),
    ('\u{1F0B}', "\u{391}\u{314}\u{300}"),
    ('\u{1F0C}', "\u{391}\u{313}\u{301}"),
    ('\u{1F0D}', "\u{391}\u{314}\u{301}"),
    ('\u{1F0E}', "\u{391}\u{313}\u{342}"),
    ('\u{1F0F}', "\u{391}\u{314}\u{342}"),
    ('\u{1F10}', "\u{3B5}\u{313}"),
    ('\u{1F11}', "\u{3B5}\u{314}"),
    ('\u{1F12}', "\u{3B5}\u{313}\u{300}"),
    ('\u{1F13}', "\u{3B5}\u{314}\u{300}"),
    ('\u{1F14}', "\u{3B5}\u{313}\u{301}"),
    ('\u{1F15}', "\u{3B5}\u{314}\u{301}"),
    ('\u{1F18}', "\u{395}\u{313}"),
    ('\u{1F19}', "\u{395}\u{314}"),
    ('\u{1F1A}', "\u{395}\u{313}\u{300}"),
    ('\u{1F1B}', "\u{395}\u{314}\u{300}"),
    ('\u{1F1C}', "\u{395}\u{313}\u{301}"),
    ('\u{1F1D}', "\u{395}\u{314}\u{301}"),
    ('\u{1F20}', "\u{3B7}\u{313}"),
    ('\u{1F21}', "\u{3B7}\u{314}"),
    ('\u{1F22}', "\u{3B7}\u{313}\u{300}"),
    ('\u{1F23}', "\u{3B7}\u{314}\u{300}"),
    ('\u{1F24}', "\u{3B7}\u{313}\u{301}"),
    ('\u{1F25}', "\u{3B7}\u{314}\u{301}"),
    ('\u{1F26}', "\u{3B7}\u{313}\u{342}"),
    ('\u{1F27}', "\u{3B7}\u{314}\u{342}"),
    ('\u{1F28}', "\u{397}\u{313}"),
    ('\u{1F29}', "\u{397}\u{314}"),
    ('\u{1F2A}', "\u{397}\u{313}\u{300}"),
    ('\u{1F2B}', "\u{397}\u{314}\u{300}"),
    ('\u{1F2C}', "\u{397}\u{313}\u{301}"),
    ('\u{1F2D}', "\u{397}\u{314}\u{301}"),
    ('\u{1F2E}', "\u{397}\u{313}\u{342}"),
    ('\u{1F2F}', "\u{397}\u{314}\u{342}"),
    ('\u{1F30}', "\u{3B9}\u{313}"),
    ('\u{1F31}', "\u{3B9}\u{314}"),
    ('\u{1F32}', "\u{3B9}\u{313}\u{300}"),
    ('\u{1F33}', "\u{3B9}\u{314}\u{300}"),
    ('\u{1F34}', "\u{3B9}\u{313}\u{301}"),
    ('\u{1F35}', "\u{3B9}\u{314}\u{301}"),
    ('\u{1F36}', "\u{3B9}\u{313}\u{342}"),
    ('\u{1F37}', "\u{3B9}\u{314}\u{342}"),
    ('\u{1F38}', "\u{399}\u{313}"),
    ('\u{1F39}', "\u{399}\u{314}"),
    ('\u{1F3A}', "\u{399}\u{313}\u{300}"),
    ('\u{1F3B}', "\u{399}\u{314}\u{300}"),
    ('\u{1F3C}', "\u{399}\u{313}\u{301}"),
    ('\u{1F3D}', "\u{399}\u{314}\u{301}"),
    ('\u{1F3E}', "\u{399}\u{313}\u{342}"),
    ('\u{1F3F}', "\u{399}\u{314}\u{342}"),
    ('\u{1F40}', "\u{3BF}\u{313}"),
    ('\u{1F41}', "\u{3BF}\u{314}"),
    ('\u{1F42}', "\u{3BF}\u{313}\u{300}"),
    ('\u{1F43}', "\u{3BF}\u{314}\u{300}"),
    ('\u{1F44}', "\u{3BF}\u{313}\u{301}"),
    ('\u{1F45}', "\u{3BF}\u{314}\u{301}"),
    ('\u{1F48}', "\u{39F}\u{313}"),
    ('\u{1F49}', "\u{39F}\u{314}"),
    ('\u{1F4A}', "\u{39F}\u{313}\u{300}"),
    ('\u{1F4B}', "\u{39F}\u{314}\u{300}"),
    ('\u{1F4C}', "\u{39F}\u{313}\u{301}"),
    ('\u{1F4D}', "\u{39F}\u{314}\u{301}"),
    ('\u{1F50}', "\u{3C5}\u{313}"),
    ('\u{1F51}', "\u{3C5}\u{314}"),
    ('\u{1F52}', "\u{3C5}\u{313}\u{300}"),
    ('\u{1F53}', "\u{3C5}\u{314}\u{300}"),
    ('\u{1F54}', "\u{3C5}\u{313}\u{301}"),
    ('\u{1F55}', "\u{3C5}\u{314}\u{301}"),
    ('\u{1F56}', "\u{3C5}\u{313}\u{342}"),
    ('\u{1F57}', "\u{3C5}\u{314}\u{342}"),
    ('\u{1F59}', "\u{3A5}\u{314}"),
    ('\u{1F5B}', "\u{3A5}\u{314}\u{300}"),
    ('\u{1F5D}', "\u{3A5}\u{314}\u{301}"),
    ('\u{1F5F}', "\u{3A5}\u{314}\u{342}"),
    ('\u{1F60}', "\u{3C9}\u{313}"),
    ('\u{1F61}', "\u{3C9}\u{314}"),
    ('\u{1F62}', "\u{3C9}\u{313}\u{300}"),
    ('\u{1F63}', "\u{3C9}\u{314}\u{300}"),
    ('\u{1F64}', "\u{3C9}\u{313}\u{301}"),
    ('\u{1F65}', "\u{3C9}\u{314}\u{301}"),
    ('\u{1F66}', "\u{3C9}\u{313}\u{342}"),
    ('\u{1F67}', "\u{3C9}\u{314}\u{342}"),
    ('\u{1F68}', "\u{3A9}\u{313}"),
    ('\u{1F69}', "\u{3A9}\u{314}"),
    ('\u{1F6A}', "\u{3A9}\u{313}\u{300}"),
    ('\u{1F6B}', "\u{3A9}\u{314}\u{300}"),
    ('\u{1F6C}', "\u{3A9}\u{313}\u{301}"),
    ('\u{1F6D}', "\u{3A9}\u{314}\u{301}"),
    ('\u{1F6E}', "\u{3A9}\u{313}\u{342}"),
    ('\u{1F6F}', "\u{3A9}\u{314}\u{342}"),
    ('\u{1F70}', "\u{3B1}\u{300}"),
    ('\u{1F71}', "\u{3B1}\u{301}"),
    ('\u{1F72}', "\u{3B5}\u{300}"),
    ('\u{1F73}', "\u{3B5}\u{301}"),
    ('\u{1F74}', "\u{3B7}\u{300}"),
    ('\u{1F75}', "\u{3B7}\u{301}"),
    ('\u{1F76}', "\u{3B9}\u{300}"),
    ('\u{1F77}', "\u{3B9}\u{301}"),
    ('\u{1F78}', "\u{3BF}\u{300}"),
    ('\u{1F79}', "\u{3BF}\u{301}"),
    ('\u{1F7A}', "\u{3C5}\u{300}"),
    ('\u{1F7B}', "\u{3C5}\u{301}"),
    ('\u{1F7C}', "\u{3C9}\u{300}"),
    ('\u{1F7D}', "\u{3C9}\u{301}"),
    ('\u{1F80}', "\u{3B1}\u{313}\u{345}"),
    ('\u{1F81}', "\u{3B1}\u{314}\u{345}"),
    ('\u{1F82}', "\u{3B1}\u{313}\u{300}\u{345}"),
    ('\u{1F83}', "\u{3B1}\u{314}\u{300}\u{345}"),
    ('\u{1F84}', "\u{3B1}\u{313}\u{301}\u{345}"),
    ('\u{1F85}', "\u{3B1}\u{314}\u{301}\u{345}"),
    ('\u{1F86}', "\u{3B1}\u{313}\u{342}\u{345}"),
    ('\u{1F87}', "\u{3B1}\u{314}\u{342}\u{345}"),
    ('\u{1F88}', "\u{391}\u{313}\u{345}"),
    ('\u{1F89}', "\u{391}\u{314}\u{345}"),
    ('\u{1F8A}', "\u{391}\u{313}\u{300}\u{345}"),
    ('\u{1F8B}', "\u{391}\u{314}\u{300}\u{345}"),
    ('\u{1F8C}', "\u{391}\u{313}\u{301}\u{345}"),
    ('\u{1F8D}', "\u{391}\u{314}\u{301}\u{345}"),
    ('\u{1F8E}', "\u{391}\u{313}\u{342}\u{345}"),
    ('\u{1F8F}', "\u{391}\u{314}\u{342}\u{345}"),
    ('\u{1F90}', "\u{3B7}\u{313}\u{345}"),
    ('\u{1F91}', "\u{3B7}\u{314}\u{345}"),
    ('\u{1F92}', "\u{3B7}\u{313}\u{300}\u{345}"),
    ('\u{1F93}', "\u{3B7}\u{314}\u{300}\u{345}"),
    ('\u{1F94}', "\u{3B7}\u{313}\u{301}\u{345}"),
    ('\u{1F95}', "\u{3B7}\u{314}\u{301}\u{345}"),
    ('\u{1F96}', "\u{3B7}\u{313}\u{342}\u{345}"),
    ('\u{1F97}', "\u{3B7}\u{314}\u{342}\u{345}"),
    ('\u{1F98}', "\u{397}\u{313}\u{345}"),
    ('\u{1F99}', "\u{397}\u{314}\u{345}"),
    ('\u{1F9A}', "\u{397}\u{313}\u{300}\u{345}"),
    ('\u{1F9B}', "\u{397}\u{314}\u{300}\u{345}"),
    ('\u{1F9C}', "\u{397}\u{313}\u{301}\u{345}"),
    ('\u{1F9D}', "\u{397}\u{314}\u{301}\u{345}"),
    ('\u{1F9E}', "\u{397}\u{313}\u{342}\u{345}"),
    ('\u{1F9F}', "\u{397}\u{314}\u{342}\u{345}"),
    ('\u{1FA0}', "\u{3C9}\u{313}\u{345}"),
    ('\u{1FA1}', "\u{3C9}\u{314}\u{345}"),
    ('\u{1FA2}', "\u{3C9}\u{313}\u{300}\u{345}"),
    ('\u{1FA3}', "\u{3C9}\u{314}\u{300}\u{345}"),
    ('\u{1FA4}', "\u{3C9}\u{313}\u{301}\u{345}"),
    ('\u{1FA5}', "\u{3C9}\u{314}\u{301}\u{345}"),
    ('\u{1FA6}', "\u{3C9}\u{313}\u{342}\u{345}"),
    ('\u{1FA7}', "\u{3C9}\u{314}\u{342}\u{345}"),
    ('\u{1FA8}', "\u{3A9}\u{313}\u{345}"),
    ('\u{1FA9}', "\u{3A9}\u{314}\u{345}"),
    ('\u{1FAA}', "\u{3A9}\u{313}\u{300}\u{345}"),
    ('\u{1FAB}', "\u{3A9}\u{314}\u{300}\u{345}"),
    ('\u{1FAC}', "\u{3A9}\u{313}\u{301}\u{345}"),
    ('\u{1FAD}', "\u{3A9}\u{314}\u{301}\u{345}"),
    ('\u{1FAE}', "\u{3A9}\u{313}\u{342}\u{345}"),
    ('\u{1FAF}', "\u{3A9}\u{314}\u{342}\u{345}"),
    ('\u{1FB0}', "\u{3B1}\u{306}"),
    ('\u{1FB1}', "\u{3B1}\u{304}"),
    ('\u{1FB2}', "\u{3B1}\u{300}\u{345}"),
    ('\u{1FB3}', "\u{3B1}\u{345}"),
    ('\u{1FB4}', "\u{3B1}\u{301}\u{345}"),
    ('\u{1FB6}', "\u{3B1}\u{342}"),
    ('\u{1FB7}', "\u{3B1}\u{342}\u{345}"),
    ('\u{1FB8}', "\u{391}\u{306}"),
    ('\u{1FB9}', "\u{391}\u{304}"),
    ('\u{1FBA}', "\u{391}\u{300}"),
    ('\u{1FBB}', "\u{391}\u{301}"),
    ('\u{1FBC}', "\u{391}\u{345}"),
    ('\u{1FBE}', "\u{3B9}"),
    ('\u{1FC2}', "\u{3B7}\u{300}\u{345}"),
    ('\u{1FC3}', "\u{3B7}\u{345}"),
    ('\u{1FC4}', "\u{3B7}\u{301}\u{345}"),
    ('\u{1FC6}', "\u{3B7}\u{342}"),
    ('\u{1FC7}', "\u{3B7}\u{342}\u{345}"),
    ('\u{1FC8}', "\u{395}\u{300}"),
    ('\u{1FC9}', "\u{395}\u{301}"),
    ('\u{1FCA}', "\u{397}\u{300}"),
    ('\u{1FCB}', "\u{397}\u{301}"),
    ('\u{1FCC}', "\u{397}\u{345}"),
    ('\u{1FD0}', "\u{3B9}\u{306}"),
    ('\u{1FD1}', "\u{3B9}\u{304}"),
    ('\u{1FD2}', "\u{3B9}\u{308}\u{300}"),
    ('\u{1FD3}', "\u{3B9}\u{308}\u{301}"),
    ('\u{1FD6}', "\u{3B9}\u{342}"),
    ('\u{1FD7}', "\u{3B9}\u{308}\u{342}"),
    ('\u{1FD8}', "\u{399}\u{306}"),
    ('\u{1FD9}', "\u{399}\u{304}"),
    ('\u{1FDA}', "\u{399}\u{300}"),
    ('\u{1FDB}', "\u{399}\u{301}"),
    ('\u{1FE0}', "\u{3C5}\u{306}"),
    ('\u{1FE1}', "\u{3C5}\u{304}"),
    ('\u{1FE2}', "\u{3C5}\u{308}\u{300}"),
    ('\u{1FE3}', "\u{3C5}\u{308}\u{301}"),
    ('\u{1FE4}', "\u{3C1}\u{313}"),
    ('\u{1FE5}', "\u{3C1}\u{314}"),
    ('\u{1FE6}', "\u{3C5}\u{342}"),
    ('\u{1FE7}', "\u{3C5}\u{308}\u{342}"),
    ('\u{1FE8}', "\u{3A5}\u{306}"),
    ('\u{1FE9}', "\u{3A5}\u{304}"),
    ('\u{1FEA}', "\u{3A5}\u{300}"),
    ('\u{1FEB}', "\u{3A5}\u{301}"),
    ('\u{1FEC}', "\u{3A1}\u{314}"),
    ('\u{1FF2}', "\u{3C9}\u{300}\u{345}"),
    ('\u{1FF3}', "\u{3C9}\u{345}"),
    ('\u{1FF4}', "\u{3C9}\u{301}\u{345}"),
    ('\u{1FF6}', "\u{3C9}\u{342}"),
    ('\u{1FF7}', "\u{3C9}\u{342}\u{345}"),
    ('\u{1FF8}', "\u{39F}\u{300}"),
    ('\u{1FF9}', "\u{39F}\u{301}"),
    ('\u{1FFA}', "\u{3A9}\u{300}"),
    ('\u{1FFB}', "\u{3A9}\u{301}"),
    ('\u{1FFC}', "\u{3A9}\u{345}"),
];

/// Append managed directories missing from `path` without disturbing user precedence.
///
/// `enabled` is false on Windows, where the helper is a no-op passthrough.
pub fn complete_managed_path(
    path: &str,
    managed_dirs: &[String],
    separator: char,
    enabled: bool,
) -> String {
    if !enabled {
        return path.to_owned();
    }
    let mut entries: Vec<String> = if path.is_empty() {
        Vec::new()
    } else {
        path.split(separator).map(str::to_owned).collect()
    };
    for directory in managed_dirs {
        if directory.is_empty() {
            continue;
        }
        if !entries.iter().any(|existing| existing == directory) {
            entries.push(directory.clone());
        }
    }
    let separator_text = separator.to_string();
    entries.join(&separator_text)
}

/// Managed PATH entries added to the kernel child environment in terminal order.
pub fn managed_path_entries(
    hermes_home: Option<&str>,
    local_bin: Option<&str>,
    pm_dirs: &[String],
) -> Vec<String> {
    let mut entries = Vec::new();
    for directory in pm_dirs {
        if !directory.is_empty() && !entries.iter().any(|existing| existing == directory) {
            entries.push(directory.clone());
        }
    }
    if let Some(home) = hermes_home.filter(|value| !value.is_empty()) {
        let trimmed = home.trim_end_matches('/');
        let managed_bin = format!("{trimmed}/bin");
        if !entries.iter().any(|existing| existing == &managed_bin) {
            entries.push(managed_bin);
        }
    }
    if let Some(bin) = local_bin.filter(|value| !value.is_empty())
        && !entries.iter().any(|existing| existing == bin)
    {
        entries.push(bin.to_owned());
    }
    entries
}

/// One persisted background process record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundProcessRecord {
    /// Session identifier owning the background job.
    pub session_id: String,
    /// Whether the process is still running.
    pub running: bool,
    /// Whether completion should start a parent turn.
    pub notify_on_complete: bool,
    /// Watch patterns armed for the job.
    pub watch_patterns: Vec<String>,
    /// Chat platform to notify on completion.
    pub watcher_platform: Option<String>,
    /// Chat identifier to notify on completion.
    pub watcher_chat_id: Option<String>,
}

/// In-memory process checkpoint registry with explicit checkpoint revisions.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProcessCheckpointRegistry {
    records: Vec<BackgroundProcessRecord>,
    revision: u64,
}

impl ProcessCheckpointRegistry {
    /// Construct an empty registry backed by an empty checkpoint.
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawn a background process and write the initial checkpoint.
    pub fn spawn(&mut self, session_id: &str) -> u64 {
        self.records.push(BackgroundProcessRecord {
            session_id: session_id.to_owned(),
            running: true,
            notify_on_complete: false,
            watch_patterns: Vec::new(),
            watcher_platform: None,
            watcher_chat_id: None,
        });
        self.write_checkpoint()
    }

    /// Persist final completion flags after the spawn checkpoint was written.
    pub fn set_completion_flags(
        &mut self,
        session_id: &str,
        notify_on_complete: bool,
        watch_patterns: &[String],
    ) -> bool {
        let Some(record) = self
            .records
            .iter_mut()
            .find(|record| record.session_id == session_id)
        else {
            return false;
        };
        record.notify_on_complete = notify_on_complete;
        record.watch_patterns = watch_patterns.to_vec();
        let _ = self.write_checkpoint();
        true
    }

    /// Persist chat routing after adoption and write the checkpoint again.
    pub fn stamp_routing(
        &mut self,
        session_id: &str,
        platform: Option<&str>,
        chat_id: Option<&str>,
    ) -> bool {
        let Some(record) = self
            .records
            .iter_mut()
            .find(|record| record.session_id == session_id)
        else {
            return false;
        };
        if let Some(platform_name) = platform.filter(|value| !value.is_empty()) {
            record.watcher_platform = Some(platform_name.to_owned());
            if let Some(chat) = chat_id.filter(|value| !value.is_empty()) {
                record.watcher_chat_id = Some(chat.to_owned());
            }
        }
        let _ = self.write_checkpoint();
        true
    }

    /// Current checkpoint revision; every persisted write advances it.
    pub fn checkpoint_revision(&self) -> u64 {
        self.revision
    }

    /// Snapshot of the records currently in the checkpoint file.
    pub fn checkpoint_records(&self) -> &[BackgroundProcessRecord] {
        &self.records
    }

    /// Look up one live record by session identifier.
    pub fn record(&self, session_id: &str) -> Option<&BackgroundProcessRecord> {
        self.records
            .iter()
            .find(|record| record.session_id == session_id)
    }

    fn write_checkpoint(&mut self) -> u64 {
        self.revision = self.revision.saturating_add(1);
        self.revision
    }
}

/// One completion watcher re-armed after a host restart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingWatcher {
    /// Session identifier of the recovered job.
    pub session_id: String,
    /// Chat platform to notify.
    pub platform: String,
    /// Chat identifier to notify.
    pub chat_id: String,
    /// Whether completion should start a turn.
    pub notify_on_complete: bool,
}

/// Result of recovering a new host from a persisted checkpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecoveryResult {
    /// Number of running processes adopted.
    pub recovered_count: usize,
    /// Completion watchers re-armed from persisted flags and routing.
    pub pending_watchers: Vec<PendingWatcher>,
}

/// Recover running jobs and re-arm completion watchers from checkpoint records.
pub fn recover_from_checkpoint(records: &[BackgroundProcessRecord]) -> RecoveryResult {
    let mut result = RecoveryResult::default();
    for record in records.iter().filter(|record| record.running) {
        result.recovered_count += 1;
        let wants_watcher = record.notify_on_complete || !record.watch_patterns.is_empty();
        if !wants_watcher {
            continue;
        }
        let Some(platform) = record.watcher_platform.as_deref() else {
            continue;
        };
        if platform.is_empty() {
            continue;
        }
        result.pending_watchers.push(PendingWatcher {
            session_id: record.session_id.clone(),
            platform: platform.to_owned(),
            chat_id: record.watcher_chat_id.clone().unwrap_or_default(),
            notify_on_complete: record.notify_on_complete,
        });
    }
    result
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Percent-decode a URI body into UTF-8, replacing invalid bytes lossily.
pub fn percent_decode_utf8(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while let Some(byte) = bytes.get(index).copied() {
        if byte == b'%' {
            let high = bytes.get(index + 1).copied().and_then(hex_value);
            let low = bytes.get(index + 2).copied().and_then(hex_value);
            if let (Some(high), Some(low)) = (high, low) {
                decoded.push((high << 4) | low);
                index += 3;
                continue;
            }
        }
        decoded.push(byte);
        index += 1;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

/// Convert a decoded `/c:/foo` URI body to `c:/foo`, optionally uppercasing the drive.
pub fn windows_drive_path(raw: &str, upper: bool) -> String {
    let bytes = raw.as_bytes();
    if bytes.first() == Some(&b'/')
        && bytes.get(2) == Some(&b':')
        && raw.is_char_boundary(2)
        && let Some(drive) = bytes.get(1).copied()
    {
        let converted = if upper {
            drive.to_ascii_uppercase()
        } else {
            drive
        };
        let mut result = String::with_capacity(raw.len().saturating_sub(1));
        result.push(char::from(converted));
        result.push_str(&raw[2..]);
        return result;
    }
    raw.to_owned()
}

fn normalize_posix_path(raw: &str) -> String {
    if raw.is_empty() {
        return ".".to_owned();
    }
    let absolute = raw.starts_with('/');
    let double_slash = raw.starts_with("//") && !raw.starts_with("///");
    let mut parts: Vec<&str> = Vec::new();
    for component in raw.split('/') {
        match component {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|last| *last != "..") {
                    let _ = parts.pop();
                } else if !absolute {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let joined = parts.join("/");
    if absolute {
        if double_slash {
            format!("//{joined}")
        } else {
            format!("/{joined}")
        }
    } else if joined.is_empty() {
        ".".to_owned()
    } else {
        joined
    }
}

fn normalize_windows_path(raw: &str) -> String {
    let replaced = raw.replace('/', "\\");
    let bytes = replaced.as_bytes();
    let has_drive =
        bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes.get(1) == Some(&b':');
    let is_unc = !has_drive && replaced.starts_with("\\\\");
    let prefix = if has_drive { &replaced[..2] } else { "" };
    let rest = if has_drive || is_unc {
        replaced.get(2..).unwrap_or("")
    } else {
        replaced.as_str()
    };
    let absolute = has_drive && rest.starts_with('\\');
    let mut parts: Vec<&str> = Vec::new();
    for component in rest.split('\\') {
        match component {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|last| *last != "..") {
                    let _ = parts.pop();
                } else if !absolute && !is_unc {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let joined = parts.join("\\");
    if has_drive {
        if absolute {
            format!("{prefix}\\{joined}")
        } else if joined.is_empty() {
            format!("{prefix}.")
        } else {
            format!("{prefix}{joined}")
        }
    } else if is_unc {
        format!("\\\\{joined}")
    } else if rest.starts_with('\\') {
        format!("\\{joined}")
    } else if joined.is_empty() {
        ".".to_owned()
    } else {
        joined
    }
}

/// Normalize a path using POSIX or Windows rules without touching the host OS.
pub fn normalize_path(raw: &str, windows: bool) -> String {
    if windows {
        normalize_windows_path(raw)
    } else {
        normalize_posix_path(raw)
    }
}

/// Parse a `file://` URI back to the path key the client opened.
pub fn uri_to_path(uri: &str, windows: bool) -> String {
    let Some(body) = uri.strip_prefix("file://") else {
        return uri.to_owned();
    };
    let decoded = percent_decode_utf8(body);
    let converted = if windows {
        let encoded_drive = body
            .as_bytes()
            .get(2..5)
            .is_some_and(|slice| slice.eq_ignore_ascii_case(b"%3a"));
        windows_drive_path(&decoded, encoded_drive)
    } else {
        decoded
    };
    normalize_path(&converted, windows)
}

fn percent_encode_path(input: &str) -> String {
    let mut encoded = String::new();
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'/' | b':' | b'-' | b'.' | b'_' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            let high = byte >> 4;
            let low = byte & 0x0f;
            encoded.push(char::from(HEX_DIGITS[usize::from(high)]));
            encoded.push(char::from(HEX_DIGITS[usize::from(low)]));
        }
    }
    encoded
}

const HEX_DIGITS: &[u8; 16] = b"0123456789ABCDEF";

/// Build a `file://` URI from an absolute path, handling spaces, Unicode, and drives.
pub fn file_uri(path: &str, windows: bool) -> String {
    let mut absolute = path.to_owned();
    if windows {
        absolute = absolute.replace('\\', "/");
        if !absolute.starts_with('/') {
            absolute.insert(0, '/');
        }
    } else if !absolute.starts_with('/') {
        absolute.insert(0, '/');
    }
    let encoded = percent_encode_path(&absolute);
    format!("file://{encoded}")
}

fn decompose_hangul(syllable: char, output: &mut String) {
    let value = u32::from(syllable);
    let offset = value - 0xAC00;
    let leading = 0x1100 + offset / 588;
    let vowel = 0x1161 + (offset % 588) / 28;
    let trailing = offset % 28;
    if let Some(character) = char::from_u32(leading) {
        output.push(character);
    }
    if let Some(character) = char::from_u32(vowel) {
        output.push(character);
    }
    if trailing > 0
        && let Some(character) = char::from_u32(0x11A7 + trailing)
    {
        output.push(character);
    }
}

const MAX_DECOMPOSITION_DEPTH: usize = 8;

fn decompose_scalar(character: char, output: &mut String, depth: usize) {
    let value = u32::from(character);
    if (0xAC00..=0xD7A3).contains(&value) {
        decompose_hangul(character, output);
        return;
    }
    if depth >= MAX_DECOMPOSITION_DEPTH {
        output.push(character);
        return;
    }
    match DECOMPOSITIONS.binary_search_by_key(&value, |(source, _)| u32::from(*source)) {
        Ok(index) => {
            if let Some((_, mapped)) = DECOMPOSITIONS.get(index) {
                for mapped_character in mapped.chars() {
                    decompose_scalar(mapped_character, output, depth + 1);
                }
            }
        }
        Err(_) => output.push(character),
    }
}

/// Canonical NFD decomposition for Latin, Greek, and Cyrillic accents plus Hangul jamo.
pub fn canonical_decompose(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for character in text.chars() {
        decompose_scalar(character, &mut output, 0);
    }
    output
}

/// Comparable file-name key: canonical decomposition plus lowercase.
pub fn name_key(text: &str) -> String {
    let decomposed = canonical_decompose(text);
    let mut key = String::new();
    for character in decomposed.chars() {
        for lowered in character.to_lowercase() {
            key.push(lowered);
        }
    }
    key
}

/// Whether a directory entry matches a typed prefix under NFC/NFD equivalence.
pub fn directory_prefix_matches(entry: &str, prefix: &str) -> bool {
    name_key(entry).starts_with(&name_key(prefix))
}

/// Filter directory entries by typed prefix, preserving on-disk spelling and sort order.
pub fn directory_completions(entries: &[String], prefix: &str) -> Vec<String> {
    let mut ordered: Vec<&String> = entries.iter().collect();
    ordered.sort();
    let prefix_key = name_key(prefix);
    ordered
        .into_iter()
        .filter(|entry| name_key(entry.as_str()).starts_with(&prefix_key))
        .cloned()
        .collect()
}

fn word_boundary_parts(name: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    for character in name.chars() {
        let separator = matches!(character, '-' | '_' | '.');
        let camel_split = character.is_uppercase()
            && !current.is_empty()
            && !current.chars().last().is_some_and(char::is_uppercase);
        if separator || camel_split {
            if !current.is_empty() {
                parts.push(std::mem::take(&mut current));
            }
            if !separator {
                current.push(character);
            }
        } else {
            current.push(character);
        }
    }
    if !current.is_empty() {
        parts.push(current);
    }
    parts
}

/// Rank a file basename against a fuzzy query, or reject with `None`.
pub fn fuzzy_basename_rank(name: &str, query: &str) -> Option<(u8, usize)> {
    let normalized = canonical_decompose(name);
    let normalized_len = normalized.chars().count();
    if query.is_empty() {
        return Some((3, normalized_len));
    }
    let name_lower = name_key(name);
    let query_lower = name_key(query);
    if query_lower.is_empty() {
        return Some((3, normalized_len));
    }
    if name_lower == query_lower {
        return Some((0, normalized_len));
    }
    if name_lower.starts_with(&query_lower) {
        return Some((1, normalized_len));
    }
    if word_boundary_parts(&normalized)
        .iter()
        .any(|part| name_key(part).starts_with(&query_lower))
    {
        return Some((2, normalized_len));
    }
    if name_lower.contains(&query_lower) {
        return Some((3, normalized_len));
    }
    let query_chars: Vec<char> = query_lower.chars().collect();
    let mut matched = 0_usize;
    for character in name_lower.chars() {
        if query_chars.get(matched) == Some(&character) {
            matched += 1;
        }
    }
    (matched == query_chars.len()).then_some((4, normalized_len))
}

/// Score a path against a fuzzy query, higher is better, zero means no match.
pub fn score_path(filepath: &str, query: &str) -> u32 {
    if query.is_empty() {
        return 1;
    }
    let basename = filepath.rsplit(['/', '\\']).next().unwrap_or(filepath);
    let file_lower = name_key(basename);
    let query_lower = name_key(query);
    if query_lower.is_empty() {
        return 0;
    }
    if file_lower == query_lower {
        return 100;
    }
    if file_lower.starts_with(&query_lower) {
        return 80;
    }
    if file_lower.contains(&query_lower) {
        return 60;
    }
    if name_key(filepath).contains(&query_lower) {
        return 40;
    }
    let query_chars: Vec<char> = query_lower.chars().collect();
    let mut matched = 0_usize;
    let mut boundary_hits = 0_usize;
    let mut previous = '_';
    for character in file_lower.chars() {
        if query_chars.get(matched) == Some(&character) {
            if matches!(previous, '_' | '-' | '.' | '/') {
                boundary_hits += 1;
            }
            matched += 1;
        }
        previous = character;
    }
    if matched < query_chars.len() {
        return 0;
    }
    if boundary_hits.saturating_mul(2) >= query_chars.len() {
        35
    } else {
        25
    }
}

fn parse_range_count(text: &str) -> Option<usize> {
    let mut parts = text.split(',');
    let start = parts.next()?;
    if start.is_empty() || !start.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let count = match parts.next() {
        Some(value) => {
            if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            value.parse::<usize>().ok()?
        }
        None => 1,
    };
    if parts.next().is_some() {
        return None;
    }
    Some(count)
}

fn parse_hunk_counts(line: &str) -> Option<(usize, usize)> {
    let rest = line.strip_prefix("@@ -")?;
    let space = rest.find(' ')?;
    let old_range = &rest[..space];
    let rest = rest.get(space + 1..)?;
    let plus = rest.strip_prefix('+')?;
    let marker = plus.find(" @@")?;
    let new_range = &plus[..marker];
    Some((parse_range_count(old_range)?, parse_range_count(new_range)?))
}

/// Indexes of real `--- a/x` and `+++ b/x` rows in a unified diff.
///
/// Inside a hunk, changed `-- comment` lines start with `--- ` and `++ x`
/// lines start with `+++ `: rows still owed to the `@@` counts stay content.
pub fn diff_file_header_rows(lines: &[&str]) -> BTreeSet<usize> {
    let mut rows = BTreeSet::new();
    let mut old_left = 0_usize;
    let mut new_left = 0_usize;
    for (index, line) in lines.iter().enumerate() {
        let next_plus = lines
            .get(index + 1)
            .is_some_and(|next| next.starts_with("+++ "));
        let next_hunk = lines
            .get(index + 2)
            .is_some_and(|next| next.starts_with("@@ -"));
        if (old_left, new_left) != (1, 1) && line.starts_with("--- ") && next_plus && next_hunk {
            old_left = 0;
            new_left = 0;
        }
        if old_left > 0 || new_left > 0 {
            if !line.starts_with('\\') {
                if !line.starts_with('+') {
                    old_left = old_left.saturating_sub(1);
                }
                if !line.starts_with('-') {
                    new_left = new_left.saturating_sub(1);
                }
            }
            continue;
        }
        if let Some((old_count, new_count)) = parse_hunk_counts(line) {
            old_left = old_count;
            new_left = new_count;
        } else if line.starts_with("--- ") || line.starts_with("+++ ") {
            rows.insert(index);
        }
    }
    rows
}

/// Split a unified diff into per-file sections at real `--- ` headers.
pub fn split_unified_diff_sections(diff: &str) -> Vec<String> {
    let lines: Vec<&str> = diff.lines().collect();
    let headers = diff_file_header_rows(&lines);
    let mut sections: Vec<Vec<&str>> = vec![Vec::new()];
    for (index, line) in lines.iter().enumerate() {
        let start_new = headers.contains(&index)
            && line.starts_with("--- ")
            && sections.last().is_some_and(|section| !section.is_empty());
        if start_new {
            sections.push(Vec::new());
        }
        if let Some(section) = sections.last_mut() {
            section.push(line);
        }
    }
    sections
        .into_iter()
        .filter(|section| !section.is_empty())
        .map(|section| section.join("\n"))
        .collect()
}

/// One parsed file block of a unified diff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffBlock {
    /// Path with any `a/` or `b/` prefix removed.
    pub path: String,
    /// Removed text, when the block contains removed lines.
    pub old_text: Option<String>,
    /// Added text, joined from added and context lines.
    pub new_text: Option<String>,
}

#[derive(Debug, Default)]
struct DiffBlockState {
    old_name: Option<String>,
    new_name: Option<String>,
    old_lines: Vec<String>,
    new_lines: Vec<String>,
}

fn flush_diff_block(state: &mut DiffBlockState, blocks: &mut Vec<DiffBlock>) {
    let new_path = state
        .new_name
        .as_deref()
        .filter(|path| !path.is_empty() && *path != "/dev/null");
    let old_path = state
        .old_name
        .as_deref()
        .filter(|path| !path.is_empty() && *path != "/dev/null");
    if let Some(path) = new_path.or(old_path) {
        let trimmed = path.trim();
        let clean = trimmed
            .strip_prefix("a/")
            .or_else(|| trimmed.strip_prefix("b/"))
            .unwrap_or(trimmed);
        let old_text = if state.old_lines.is_empty() {
            None
        } else {
            Some(state.old_lines.join("\n"))
        };
        let new_text = Some(state.new_lines.join("\n"));
        blocks.push(DiffBlock {
            path: clean.to_owned(),
            old_text,
            new_text,
        });
    }
    state.old_name = None;
    state.new_name = None;
    state.old_lines.clear();
    state.new_lines.clear();
}

/// Parse a unified diff into one content block per real file header pair.
pub fn parse_unified_diff_blocks(diff: &str) -> Vec<DiffBlock> {
    let lines: Vec<&str> = diff.lines().collect();
    let headers = diff_file_header_rows(&lines);
    let mut blocks = Vec::new();
    let mut state = DiffBlockState::default();
    for (index, line) in lines.iter().enumerate() {
        if headers.contains(&index) && line.starts_with("--- ") {
            flush_diff_block(&mut state, &mut blocks);
            state.old_name = line.get(4..).map(|value| value.trim().to_owned());
        } else if headers.contains(&index) {
            state.new_name = line.get(4..).map(|value| value.trim().to_owned());
        } else if line.starts_with("@@") || (state.old_name.is_none() && state.new_name.is_none()) {
            // Skip hunk headers and preamble lines outside a diff block.
        } else if let Some(content) = line.strip_prefix('+') {
            state.new_lines.push(content.to_owned());
        } else if let Some(content) = line.strip_prefix('-') {
            state.old_lines.push(content.to_owned());
        } else if let Some(content) = line.strip_prefix(' ') {
            state.old_lines.push(content.to_owned());
            state.new_lines.push(content.to_owned());
        }
    }
    flush_diff_block(&mut state, &mut blocks);
    blocks
}

/// Count added and removed content lines, ignoring real file header rows.
pub fn extract_line_deltas(diff: &str) -> Option<(usize, usize)> {
    let lines: Vec<&str> = diff.lines().collect();
    let headers = diff_file_header_rows(&lines);
    let mut added = 0_usize;
    let mut removed = 0_usize;
    for (index, line) in lines.iter().enumerate() {
        if headers.contains(&index) {
            continue;
        }
        if line.starts_with('+') {
            added += 1;
        } else if line.starts_with('-') {
            removed += 1;
        }
    }
    if added == 0 && removed == 0 {
        None
    } else {
        Some((added, removed))
    }
}

/// Artifact kind inferred from a Markdown destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactKind {
    /// An embedded image.
    Image,
    /// A local file link or path.
    File,
    /// A web link.
    Link,
}

/// One artifact scraped from Markdown text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactCandidate {
    /// Artifact classification.
    pub kind: ArtifactKind,
    /// Destination value with spacing preserved.
    pub value: String,
    /// Display label, normally the final path segment.
    pub label: String,
}

/// Whether a string is a Windows drive or UNC path.
pub fn is_windows_path(value: &str) -> bool {
    let bytes = value.as_bytes();
    let drive = bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes.get(1) == Some(&b':')
        && bytes
            .get(2)
            .is_some_and(|byte| matches!(byte, b'/' | b'\\'));
    drive || value.starts_with("\\\\")
}

/// Label an artifact value by its final path segment, handling Windows paths.
pub fn artifact_label(value: &str) -> String {
    if is_windows_path(value) {
        return value
            .rsplit(['\\', '/'])
            .find(|segment| !segment.is_empty())
            .unwrap_or(value)
            .to_owned();
    }
    let without_suffix = value.split(['?', '#']).next().unwrap_or(value);
    without_suffix
        .rsplit(['/', '\\'])
        .find(|segment| !segment.is_empty())
        .unwrap_or(value)
        .to_owned()
}

fn has_http_scheme(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"http://"))
        || bytes
            .get(..8)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"https://"))
}

fn looks_like_image(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    let without_suffix = lower.split(['?', '#']).next().unwrap_or(&lower);
    [".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp"]
        .iter()
        .any(|extension| without_suffix.ends_with(*extension))
}

fn skip_markdown_space(bytes: &[u8], mut index: usize) -> usize {
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    index
}

fn parse_markdown_destination(
    text: &str,
    start: usize,
    last_close_paren: Option<usize>,
    scan_stops: &[usize],
) -> Option<(String, usize)> {
    if last_close_paren.is_none_or(|last| start >= last) {
        return None;
    }
    let bytes = text.as_bytes();
    let mut index = skip_markdown_space(bytes, start);
    let destination = if bytes.get(index).copied()? == b'<' {
        let content_start = index + 1;
        let mut close = None;
        let mut cursor = content_start;
        while let Some(byte) = bytes.get(cursor).copied() {
            if byte == b'>' {
                close = Some(cursor);
                break;
            }
            if byte == b'<' || byte == b'\n' {
                return None;
            }
            cursor += 1;
        }
        let close = close?;
        if close == content_start {
            return None;
        }
        index = close + 1;
        text.get(content_start..close)?.to_owned()
    } else {
        let content_start = index;
        while let Some(byte) = bytes.get(index).copied() {
            if byte.is_ascii_whitespace() || byte == b')' {
                break;
            }
            if byte == b'(' {
                let stop = scan_stops
                    .get(index + 1)
                    .copied()
                    .unwrap_or(scan_stops.len());
                if bytes.get(stop) != Some(&b')') {
                    return None;
                }
                index = stop + 1;
                continue;
            }
            index += 1;
        }
        if index == content_start {
            return None;
        }
        text.get(content_start..index)?.to_owned()
    };
    let before_space = index;
    let after_space = skip_markdown_space(bytes, index);
    if after_space > before_space
        && let Some(quote) = bytes.get(after_space).copied()
        && (quote == b'"' || quote == b'\'')
    {
        let mut close = after_space + 1;
        let mut found = None;
        while let Some(byte) = bytes.get(close).copied() {
            if byte == quote {
                found = Some(close);
                break;
            }
            if byte == b'\n' {
                return None;
            }
            close += 1;
        }
        index = found? + 1;
        index = skip_markdown_space(bytes, index);
    } else {
        index = after_space;
    }
    if bytes.get(index) != Some(&b')') {
        return None;
    }
    Some((destination, index + 1))
}

/// Scrape image and link destinations from Markdown text the CommonMark way.
pub fn extract_markdown_artifacts(text: &str) -> Vec<ArtifactCandidate> {
    let mut candidates = Vec::new();
    let bytes = text.as_bytes();
    let last_close_paren = text.rfind(')');
    let mut scan_stops = vec![bytes.len(); bytes.len() + 1];
    let mut next_stop = bytes.len();
    for (index, byte) in bytes.iter().copied().enumerate().rev() {
        if byte == b'(' || byte == b')' || byte.is_ascii_whitespace() {
            next_stop = index;
        }
        scan_stops[index] = next_stop;
    }
    let mut scan = 0_usize;
    let mut last_open_bracket: Option<usize> = None;
    while scan < bytes.len() {
        if last_close_paren.is_none_or(|last| scan >= last) {
            break;
        }
        if bytes.get(scan) == Some(&b'[') {
            last_open_bracket = Some(scan);
            scan += 1;
            continue;
        }
        if bytes.get(scan) != Some(&b']') || bytes.get(scan + 1) != Some(&b'(') {
            scan += 1;
            continue;
        }
        let close_bracket = scan;
        let destination_start = close_bracket + 2;
        let Some(open_bracket) = last_open_bracket.take() else {
            scan = destination_start;
            continue;
        };
        let is_image = open_bracket > 0 && bytes.get(open_bracket - 1) == Some(&b'!');
        let Some(label) = text.get(open_bracket + 1..close_bracket) else {
            scan = destination_start;
            continue;
        };
        if !is_image && label.is_empty() {
            scan = destination_start;
            continue;
        }
        let Some((value, end)) =
            parse_markdown_destination(text, destination_start, last_close_paren, &scan_stops)
        else {
            scan = destination_start;
            continue;
        };
        let kind = if is_image {
            if looks_like_image(&value) {
                ArtifactKind::Image
            } else {
                ArtifactKind::File
            }
        } else if has_http_scheme(&value) {
            ArtifactKind::Link
        } else {
            ArtifactKind::File
        };
        let display_label = artifact_label(&value);
        candidates.push(ArtifactCandidate {
            kind,
            value,
            label: display_label,
        });
        scan = end;
    }
    candidates
}

fn char_eq_ignore_case(first: char, second: char) -> bool {
    first.to_lowercase().eq(second.to_lowercase())
}

fn is_word_character(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

fn is_space_or_tab(character: char) -> bool {
    matches!(character, ' ' | '\t')
}

fn token_matches_at(body: &[char], token: &[char], index: usize, localpart: bool) -> bool {
    if localpart {
        if index > 0
            && body
                .get(index - 1)
                .is_some_and(|character| is_word_character(*character))
        {
            return false;
        }
        match body.get(index) {
            Some(character) if char_eq_ignore_case(*character, '@') => {}
            _ => return false,
        }
    }
    let start = if localpart { index + 1 } else { index };
    if start.saturating_add(token.len()) > body.len() {
        return false;
    }
    for (offset, expected) in token.iter().enumerate() {
        let Some(actual) = body.get(start + offset) else {
            return false;
        };
        if !char_eq_ignore_case(*actual, *expected) {
            return false;
        }
    }
    if localpart {
        let after = start + token.len();
        let Some(previous) = after.checked_sub(1).and_then(|at| body.get(at)).copied() else {
            return false;
        };
        let next_is_word = body
            .get(after)
            .is_some_and(|character| is_word_character(*character));
        if is_word_character(previous) == next_is_word {
            return false;
        }
    }
    true
}

fn max_token_start(body: &[char], token: &[char], localpart: bool) -> Option<usize> {
    if token.is_empty() {
        return None;
    }
    let needed = token.len().checked_add(usize::from(localpart))?;
    body.len().checked_sub(needed)
}

fn find_token_start(body: &[char], token: &[char], localpart: bool) -> Option<usize> {
    let max_start = max_token_start(body, token, localpart)?;
    (0..=max_start).find(|&index| token_matches_at(body, token, index, localpart))
}

fn find_punctuation_token_start(
    body: &[char],
    token: &[char],
    localpart: bool,
    token_len: usize,
) -> Option<usize> {
    let max_start = max_token_start(body, token, localpart)?;
    (0..=max_start).find(|&index| {
        token_matches_at(body, token, index, localpart)
            && body
                .get(index + token_len)
                .is_some_and(|character| matches!(character, ',' | '.' | ';' | ':' | '!' | '?'))
    })
}

fn strip_token_chars(body: &mut Vec<char>, token: &[char], localpart: bool) {
    let mut chars = body.clone();
    let token_len = token.len() + usize::from(localpart);
    // Rule 1: remove spacing before a mention followed directly by punctuation.
    while let Some(index) = find_punctuation_token_start(&chars, token, localpart, token_len) {
        let end = index + token_len;
        let mut start = index;
        while start > 0 && is_space_or_tab(chars[start - 1]) {
            start -= 1;
        }
        chars.drain(start..end);
    }
    // Rule 2: remove the mention and, at line start/after whitespace, its trailing spaces.
    while let Some(index) = find_token_start(&chars, token, localpart) {
        let end = index + token_len;
        let at_boundary = index == 0
            || chars
                .get(index - 1)
                .is_some_and(|character| character.is_whitespace());
        let remove_end = if at_boundary {
            let mut cursor = end;
            while chars
                .get(cursor)
                .is_some_and(|character| is_space_or_tab(*character))
            {
                cursor += 1;
            }
            cursor
        } else {
            end
        };
        chars.drain(index..remove_end);
    }
    *body = chars;
}

/// Strip Matrix mentions while preserving every non-mention space and indentation.
pub fn strip_matrix_mentions(body: &str, user_id: Option<&str>, localpart: Option<&str>) -> String {
    if body.is_empty() {
        return String::new();
    }
    let mut chars: Vec<char> = body.chars().collect();
    if let Some(id) = user_id.filter(|value| !value.is_empty()) {
        let token: Vec<char> = id.chars().collect();
        strip_token_chars(&mut chars, &token, false);
    }
    if let Some(local) = localpart.filter(|value| !value.is_empty()) {
        let token: Vec<char> = local.chars().collect();
        strip_token_chars(&mut chars, &token, true);
    }
    let result: String = chars.into_iter().collect();
    result.trim().to_owned()
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::useless_vec,
    clippy::indexing_slicing,
    clippy::similar_names
)]
mod tests {
    use super::*;

    #[test]
    fn kernel_path_inherits_managed_hermes_bin_without_duplicates() {
        let managed = managed_path_entries(Some("/opt/hermes"), Some("/home/user/.local/bin"), &[]);
        assert_eq!(
            complete_managed_path("/usr/bin:/bin", &managed, ':', true),
            "/usr/bin:/bin:/opt/hermes/bin:/home/user/.local/bin"
        );
        let already_present = "/opt/hermes/bin:/usr/bin:/bin";
        let completed = complete_managed_path(already_present, &managed, ':', true);
        let entries: Vec<&str> = completed.split(':').collect();
        assert_eq!(entries[0], "/opt/hermes/bin");
        assert_eq!(
            entries
                .iter()
                .filter(|entry| **entry == "/opt/hermes/bin")
                .count(),
            1
        );
    }

    #[test]
    fn kernel_path_completion_is_windows_noop_and_orders_pm_dirs_first() {
        let managed = managed_path_entries(
            Some("/opt/hermes/"),
            None,
            &["/opt/pm".to_owned(), "/opt/pm".to_owned()],
        );
        assert_eq!(
            managed,
            vec!["/opt/pm".to_owned(), "/opt/hermes/bin".to_owned()]
        );
        assert_eq!(
            complete_managed_path("C:\\Windows", &managed, ';', false),
            "C:\\Windows"
        );
        assert_eq!(
            complete_managed_path("", &managed, ':', true),
            "/opt/pm:/opt/hermes/bin"
        );
    }

    #[test]
    fn notify_checkpoint_survives_restart_and_rearms_watcher() {
        let mut registry = ProcessCheckpointRegistry::new();
        let spawn_revision = registry.spawn("proc-1");
        assert_eq!(spawn_revision, 1);
        assert!(!registry.record("proc-1").unwrap().notify_on_complete);
        assert!(registry.set_completion_flags("proc-1", true, &[]));
        assert!(registry.stamp_routing("proc-1", Some("telegram"), Some("42")));
        assert_eq!(registry.checkpoint_revision(), 3);
        let record = registry.record("proc-1").unwrap();
        assert!(record.notify_on_complete);
        assert_eq!(record.watcher_platform.as_deref(), Some("telegram"));
        assert_eq!(record.watcher_chat_id.as_deref(), Some("42"));

        let recovered = recover_from_checkpoint(registry.checkpoint_records());
        assert_eq!(recovered.recovered_count, 1);
        assert_eq!(
            recovered.pending_watchers,
            vec![PendingWatcher {
                session_id: "proc-1".to_owned(),
                platform: "telegram".to_owned(),
                chat_id: "42".to_owned(),
                notify_on_complete: true,
            }]
        );
    }

    #[test]
    fn watch_patterns_and_adopted_routing_persist_their_checkpoint() {
        let mut registry = ProcessCheckpointRegistry::new();
        let _ = registry.spawn("proc-2");
        assert!(registry.set_completion_flags("proc-2", false, &["ready".to_owned()]));
        assert!(registry.stamp_routing("proc-2", Some("slack"), Some("C9")));
        let recovered = recover_from_checkpoint(registry.checkpoint_records());
        assert_eq!(recovered.recovered_count, 1);
        assert_eq!(
            recovered.pending_watchers,
            vec![PendingWatcher {
                session_id: "proc-2".to_owned(),
                platform: "slack".to_owned(),
                chat_id: "C9".to_owned(),
                notify_on_complete: false,
            }]
        );
        assert!(!registry.set_completion_flags("missing", true, &[]));
    }

    #[test]
    fn windows_drive_check_decodes_before_and_preserves_drive_case() {
        let raw = "file:///c%3A/project/Home.php";
        assert_eq!(uri_to_path(raw, true), "C:\\project\\Home.php");
        assert_eq!(
            windows_drive_path("/c:/CNews/Home.php", true),
            "C:/CNews/Home.php"
        );
        assert_eq!(
            windows_drive_path("/c:/CNews/Home.php", false),
            "c:/CNews/Home.php"
        );
        for body in ["/home/user/project", "/c", ""] {
            assert_eq!(windows_drive_path(body, true), body);
        }
    }

    #[test]
    fn uris_we_sent_keep_their_drive_case_exactly() {
        let upper = "C:\\project\\Home.php";
        assert_eq!(file_uri(upper, true), "file:///C:/project/Home.php");
        assert_eq!(uri_to_path(&file_uri(upper, true), true), upper);
        let lower = "c:\\project\\Home.php";
        assert_eq!(file_uri(lower, true), "file:///c:/project/Home.php");
        assert_eq!(uri_to_path(&file_uri(lower, true), true), lower);
    }

    #[test]
    fn windows_unc_paths_preserve_double_leading_backslash() {
        let unc = r"\\server\share\a.txt";
        let uri = file_uri(unc, true);
        assert_eq!(uri_to_path(&uri, true), unc);
        assert_eq!(normalize_path(r"\\server\share\a.txt", true), unc);
        assert_eq!(normalize_path(r"//server/share/a.txt", true), unc);
        assert_eq!(
            normalize_path(r"\server\share\a.txt", true),
            r"\server\share\a.txt"
        );
        assert_ne!(uri_to_path(&uri, true), r"\server\share\a.txt");
    }

    #[test]
    fn posix_uris_round_trip_spaces_and_unicode() {
        assert_eq!(
            uri_to_path("file:///home/user/a%20b.txt", false),
            "/home/user/a b.txt"
        );
        assert_eq!(
            uri_to_path("file:///home/user/%E4%B8%AD%E6%96%87.py", false),
            "/home/user/\u{4E2D}\u{6587}.py"
        );
        for name in [
            "plain.py",
            "with space.py",
            "\u{4E2D}\u{6587}.py",
            "a/b/c.py",
        ] {
            let path = format!("/workspace/{name}");
            assert_eq!(uri_to_path(&file_uri(&path, false), false), path);
        }
        assert_eq!(
            uri_to_path("https://example.com/x", false),
            "https://example.com/x"
        );
        assert_eq!(uri_to_path("", false), "");
    }

    #[test]
    fn nfd_decomposed_names_match_nfc_queries() {
        let resume_nfd = "Re\u{301}sume\u{301}.pdf";
        assert_eq!(canonical_decompose("R\u{00E9}sum\u{00E9}.pdf"), resume_nfd);
        assert_eq!(name_key(resume_nfd), name_key("R\u{00E9}sum\u{00E9}.pdf"));
        assert_eq!(
            fuzzy_basename_rank(resume_nfd, "r\u{00E9}sum\u{00E9}.pdf").map(|(tier, _)| tier),
            Some(0)
        );
        assert_eq!(
            fuzzy_basename_rank(resume_nfd, "r\u{00E9}sum\u{00E9}").map(|(tier, _)| tier),
            Some(1)
        );
        assert_eq!(
            fuzzy_basename_rank(resume_nfd, "r\u{00E9}su").map(|(tier, _)| tier),
            Some(1)
        );
        let hangul_nfd = "한글문서.md";
        let decomposed = canonical_decompose(hangul_nfd);
        assert_ne!(decomposed, hangul_nfd);
        assert_eq!(name_key(&decomposed), name_key(hangul_nfd));
        assert_eq!(
            fuzzy_basename_rank(&decomposed, "한글").map(|(tier, _)| tier),
            Some(1)
        );
        assert_eq!(canonical_decompose("\u{01DE}"), "A\u{0308}\u{0304}");
        assert_eq!(name_key("\u{01DE}"), name_key("A\u{0308}\u{0304}"));
    }

    #[test]
    fn greek_and_cyrillic_names_match_decomposed_forms() {
        assert_eq!(canonical_decompose("\u{0386}"), "\u{0391}\u{0301}");
        assert_eq!(name_key("\u{0386}"), name_key("\u{0391}\u{0301}"));
        assert_eq!(name_key("\u{0386}"), name_key("\u{03AC}"));
        assert_eq!(
            canonical_decompose("\u{0388}\u{0389}\u{038A}\u{038C}\u{038E}\u{038F}"),
            "\u{0395}\u{0301}\u{0397}\u{0301}\u{0399}\u{0301}\u{039F}\u{0301}\u{03A5}\u{0301}\u{03A9}\u{0301}"
        );
        assert_eq!(
            canonical_decompose("\u{03AC}\u{03AD}\u{03AE}\u{03AF}\u{03CC}\u{03CD}\u{03CE}"),
            "\u{03B1}\u{0301}\u{03B5}\u{0301}\u{03B7}\u{0301}\u{03B9}\u{0301}\u{03BF}\u{0301}\u{03C5}\u{0301}\u{03C9}\u{0301}"
        );
        assert_eq!(canonical_decompose("\u{0401}"), "\u{0415}\u{0308}");
        assert_eq!(
            name_key("\u{0401}\u{043B}\u{043A}\u{0430}"),
            name_key("\u{0415}\u{0308}\u{043B}\u{043A}\u{0430}")
        );
        assert!(directory_prefix_matches(
            "\u{0386}\u{03BB}\u{03C6}\u{03B1}.pdf",
            "\u{0391}\u{0301}\u{03BB}"
        ));
        let mut previous = 0_u32;
        for (source, _) in DECOMPOSITIONS {
            let scalar = u32::from(*source);
            assert!(scalar > previous);
            previous = scalar;
        }
    }

    #[test]
    fn directory_completions_keep_on_disk_spelling_and_match_nfd() {
        let entries = vec![
            "Re\u{301}sume\u{301}.pdf".to_owned(),
            "notes.txt".to_owned(),
            "E\u{0301}bauches".to_owned(),
        ];
        let matched = directory_completions(&entries, "r\u{00E9}su");
        assert_eq!(matched, vec!["Re\u{301}sume\u{301}.pdf".to_owned()]);
        let folders = vec!["E\u{0301}bauches".to_owned()];
        assert_eq!(
            directory_completions(&folders, "\u{00E9}bau"),
            vec!["E\u{0301}bauches".to_owned()]
        );
        assert_eq!(
            score_path("src/Re\u{301}sume\u{301}.pdf", "r\u{00E9}sum\u{00E9}.pdf"),
            100
        );
        assert_eq!(
            score_path("src/Re\u{301}sume\u{301}.pdf", "r\u{00E9}sum\u{00E9}"),
            80
        );
        assert_eq!(score_path("appChrome.tsx", "chrome"), 60);
        assert_eq!(
            fuzzy_basename_rank("appChrome.tsx", "chrome").map(|(tier, _)| tier),
            Some(2)
        );
    }

    const SQL_DIFF: &str = "--- a/one.sql\n+++ b/one.sql\n@@ -1,3 +1,3 @@\n--- old note\n+-- new note\n SELECT 1;\n--- keep\n+++ plus\n--- a/two.sql\n+++ b/two.sql\n@@ -1,3 +1,3 @@\n--- old note\n+-- new note\n SELECT 1;\n--- keep\n+++ plus";

    #[test]
    fn changed_comment_lines_are_content_not_diff_headers() {
        let lines: Vec<&str> = SQL_DIFF.lines().collect();
        let headers = diff_file_header_rows(&lines);
        assert_eq!(headers.len(), 4);
        assert!(headers.contains(&0));
        assert!(headers.contains(&1));
        assert_eq!(extract_line_deltas(SQL_DIFF), Some((4, 4)));
        let sections = split_unified_diff_sections(SQL_DIFF);
        assert_eq!(sections.len(), 2);
        let shown = sections.join("\n");
        assert_eq!(shown.matches("--- old note").count(), 2);
        assert_eq!(shown.matches("+++ plus").count(), 2);
        assert_eq!(shown.matches("+++ b/").count(), 2);
    }

    #[test]
    fn diff_blocks_keep_both_files_and_comment_content() {
        let blocks = parse_unified_diff_blocks(SQL_DIFF);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].path, "one.sql");
        assert_eq!(blocks[1].path, "two.sql");
        let old = blocks[0].old_text.as_deref().unwrap();
        let new = blocks[0].new_text.as_deref().unwrap();
        assert_eq!(old, "-- old note\nSELECT 1;\n-- keep");
        assert_eq!(new, "-- new note\nSELECT 1;\n++ plus");
    }

    #[test]
    fn fused_header_after_file_without_final_newline_is_kept() {
        let diff = "--- a/a.json\n+++ b/a.json\n@@ -1 +1 @@\n-{\"v\":1}+{\"v\":2}\n--- a/b.txt\n+++ b/b.txt\n@@ -1 +1 @@\n-old\n+new\n";
        let blocks = parse_unified_diff_blocks(diff);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].path, "a.json");
        assert_eq!(blocks[1].path, "b.txt");
        let sections = split_unified_diff_sections(diff);
        assert!(
            sections
                .iter()
                .any(|section| section.starts_with("--- a/b.txt"))
        );
    }

    #[test]
    fn markdown_destinations_preserve_spaces_parens_and_titles() {
        let text = [
            "![chart](</home/u/My Pictures/q3 chart.png>)",
            "Saved [report](<~/Reports/Q3 (final).pdf>)",
            "![logo](/srv/out/logo.png \"Company logo\")",
            "Wrote [notes](/srv/out/notes_(v2).md)",
        ]
        .join("\n");
        let mut values: Vec<String> = extract_markdown_artifacts(&text)
            .into_iter()
            .map(|artifact| artifact.value)
            .collect();
        values.sort();
        let mut expected = vec![
            "/home/u/My Pictures/q3 chart.png".to_owned(),
            "~/Reports/Q3 (final).pdf".to_owned(),
            "/srv/out/logo.png".to_owned(),
            "/srv/out/notes_(v2).md".to_owned(),
        ];
        expected.sort();
        assert_eq!(values, expected);
    }

    #[test]
    fn malformed_repeated_closing_brackets_parse_in_linear_time() {
        let malformed = "](".repeat(50_000);
        assert_eq!(extract_markdown_artifacts(&malformed), Vec::new());
        let trailing = format!("[ok](notes.txt){}", "](".repeat(50_000));
        let artifacts = extract_markdown_artifacts(&trailing);
        assert_eq!(artifacts.len(), 1);
        assert_eq!(artifacts[0].value, "notes.txt");
        assert_eq!(artifacts[0].kind, ArtifactKind::File);
    }

    #[test]
    fn repeated_unclosed_markdown_parens_parse_in_linear_time() {
        let empty_labels = "[](".repeat(50_000);
        assert_eq!(extract_markdown_artifacts(&empty_labels), Vec::new());
        let nested_opens = "[a]((".repeat(50_000);
        assert_eq!(extract_markdown_artifacts(&nested_opens), Vec::new());
    }

    #[test]
    fn uppercase_http_schemes_are_classified_as_links() {
        for value in ["HTTPS://example.test/a", "HtTp://example.test/b"] {
            let text = format!("[x]({value})");
            let artifacts = extract_markdown_artifacts(&text);
            assert_eq!(artifacts.len(), 1);
            assert_eq!(artifacts[0].kind, ArtifactKind::Link);
            assert_eq!(artifacts[0].value, value);
        }
        let ftp = extract_markdown_artifacts("[x](FTP://example.test/a)");
        assert_eq!(ftp.len(), 1);
        assert_eq!(ftp[0].kind, ArtifactKind::File);
    }

    #[test]
    fn spaced_angle_windows_image_is_labelled_by_file_name() {
        let text = "Saved ![render](<C:\\Users\\me\\My Renders\\frame 01.webp>)";
        let artifacts = extract_markdown_artifacts(text);
        assert_eq!(artifacts.len(), 1);
        assert_eq!(artifacts[0].kind, ArtifactKind::Image);
        assert_eq!(artifacts[0].label, "frame 01.webp");
        assert_eq!(
            artifacts[0].value,
            "C:\\Users\\me\\My Renders\\frame 01.webp"
        );
        assert_eq!(
            artifact_label("https://example.com/a/logo.png?x=1"),
            "logo.png"
        );
    }

    #[test]
    fn matrix_mention_strip_preserves_pasted_code_indentation() {
        let code = "def f(x):\n    if x:\n        return 1\n\n    return 2";
        let body = format!("@hermes:example.org fix:\n{code}");
        assert_eq!(
            strip_matrix_mentions(&body, Some("@hermes:example.org"), Some("hermes")),
            format!("fix:\n{code}")
        );
    }

    #[test]
    fn matrix_mention_strip_removes_only_mention_spacing() {
        assert_eq!(
            strip_matrix_mentions(
                "hello @hermes, how are you",
                Some("@hermes:example.org"),
                Some("hermes")
            ),
            "hello, how are you"
        );
        assert_eq!(
            strip_matrix_mentions(
                "ask @hermes about it",
                Some("@hermes:example.org"),
                Some("hermes")
            ),
            "ask about it"
        );
        assert_eq!(
            strip_matrix_mentions(
                "thanks,@hermes please",
                Some("@hermes:example.org"),
                Some("hermes")
            ),
            "thanks, please"
        );
        assert_eq!(
            strip_matrix_mentions("", Some("@hermes:example.org"), Some("hermes")),
            ""
        );
    }
}
