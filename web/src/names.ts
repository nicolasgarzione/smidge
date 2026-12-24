// Player names. The server runs this; the filter covers English and is not perfect, so names can also be removed by hand.
import { RegExpMatcher, englishDataset, englishRecommendedTransformers } from 'obscenity'
const matcher = new RegExpMatcher({ ...englishDataset.build(), ...englishRecommendedTransformers })

/** Returns the cleaned name, or an error to show the player. */
export function checkName(raw: unknown): { name: string } | { error: string } {
  const name = String(raw ?? '').normalize('NFKC').replace(/\s+/g, ' ').trim()
  if (name.length < 2 || name.length > 14) return { error: 'Use 2 to 14 characters.' }
  if (!/^[\p{Script=Latin}\p{M}0-9 ._'’-]+$/u.test(name) || !/\p{L}/u.test(name)) return { error: 'Use letters and numbers.' }
  const plain = name.normalize('NFD').replace(/\p{M}/gu, '')
  // Also check with separators removed, so spacing a word out doesn't hide it.
  if ([name, plain, plain.replace(/[^\p{L}0-9]/gu, '')].some(v => matcher.hasMatch(v))) return { error: 'Pick a different name.' }
  return { name }
}
/** Two names that look alike count as the same player: case, accents and spacing are ignored. */
export const nameKey = (name: string) => name.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/[^\p{L}0-9]/gu, '')
