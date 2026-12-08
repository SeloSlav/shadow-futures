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
  published: "2026-12-08",
  image: "/illustrations/shelf-shadow-future.webp",
  imageAlt: "Two versions of a shop shelf show how a different product could have won the first sale.",
};

export const BLOG_POSTS = [EPISTEMIC_MONOPOLIES];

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
