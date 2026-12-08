import { AUTHOR } from "@/lib/paper/citation";
import { SITE_ORIGIN } from "@/lib/site";

export const BLOG = {
  path: "/blog",
  title: "AI Economics and Competition Blog",
  description: "Essays by Martin Erlic on AI economics, market power, and the chances people get to test an idea and earn a living.",
};

export const EPISTEMIC_MONOPOLIES = {
  path: "/blog/ai-agents-epistemic-monopolies",
  title: "AI Agents and the Rise of Epistemic Monopolies",
  description: "When AI agents can build a product overnight, who gets a first customer? Martin Erlic on epistemic monopolies, the comparison budget, and taxing excess profits.",
  standfirst: "An AI agent can help a stranger build a rival product. Who can get that stranger a first customer?",
  section: "AI economics",
  published: "2026-12-08",
  image: "/illustrations/shelf-shadow-future.webp",
  imageAlt: "Two versions of a shop shelf show how a different product could have won the first sale.",
};

export const LOTTERY_ECONOMY = {
  path: "/blog/musiclab-creator-economy-lottery",
  title: "Do We Want a Lottery Economy?",
  description: "What MusicLab’s parallel charts, Ethereum’s switch to proof of stake, and Black Mirror tell us about creator income and the rewards people can accept as fair.",
  standfirst: "A hit song gives strangers something to sing together. What gives a chart the authority to decide who can pay the rent?",
  section: "Creator economy",
  published: "2026-12-08",
  image: "/illustrations/musiclab-lockdown-rank.png",
  imageAlt: "Lockdown by 52metro ranked 26th without popularity cues, first in one MusicLab world and 40th in another, out of 48 songs.",
};

// For posts published on the same day, keep the newer release first here.
export const BLOG_POSTS = [LOTTERY_ECONOMY, EPISTEMIC_MONOPOLIES].sort(
  (a, b) => b.published.localeCompare(a.published),
);
export type BlogPost = (typeof BLOG_POSTS)[number];

export const BLOG_AUTHOR = {
  "@type": "Person",
  name: AUTHOR.name,
  url: `${SITE_ORIGIN}${AUTHOR.path}`,
};

export function formatBlogDate(date: string) {
  return new Intl.DateTimeFormat("en-US", {
    dateStyle: "long",
    timeZone: "UTC",
  }).format(new Date(date));
}
