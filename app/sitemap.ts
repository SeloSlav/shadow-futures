import type { MetadataRoute } from "next";

import { BOOK } from "@/lib/book";
import { BLOG, BLOG_POSTS } from "@/lib/blog";
import { SITE_ORIGIN } from "@/lib/site";
import { ACQUISITION_PAPER, COMPANION_PAPERS, RESEARCH_PUBLISHED_DATE, RESEARCH_UPDATED_DATE } from "@/lib/papers";
import { PAPER } from "@/lib/paper/citation";

export default function sitemap(): MetadataRoute.Sitemap {
  const discoveryModified = new Date("2026-10-17T00:00:00.000Z");
  const directiveModified = new Date("2026-12-04T00:00:00.000Z");
  const paperModified = new Date(PAPER.modifiedDate);
  const researchModified = new Date(`${RESEARCH_PUBLISHED_DATE}T00:00:00.000Z`);
  const catalogueModified = new Date(`${RESEARCH_UPDATED_DATE}T00:00:00.000Z`);
  const siteCopyModified = new Date("2026-11-24T00:00:00.000Z");
  const bookPdfModified = new Date(`${BOOK.date}T00:00:00.000Z`);
  const blogModified = BLOG_POSTS.length ? new Date(BLOG_POSTS[0].published) : undefined;

  return [
    { url: SITE_ORIGIN, lastModified: new Date(Math.max(catalogueModified.getTime(), siteCopyModified.getTime(), blogModified?.getTime() ?? 0)) },
    { url: `${SITE_ORIGIN}/book`, lastModified: discoveryModified },
    { url: `${SITE_ORIGIN}${BLOG.path}`, lastModified: blogModified },
    ...BLOG_POSTS.map((post) => ({ url: `${SITE_ORIGIN}${post.path}`, lastModified: new Date(post.published) })),
    { url: `${SITE_ORIGIN}/paper`, lastModified: paperModified },
    { url: `${SITE_ORIGIN}/papers`, lastModified: catalogueModified },
    { url: `${SITE_ORIGIN}${ACQUISITION_PAPER.evidencePath}`, lastModified: new Date(ACQUISITION_PAPER.publishedDate) },
    { url: `${SITE_ORIGIN}/playground`, lastModified: new Date("2026-11-21T00:00:00.000Z") },
    { url: `${SITE_ORIGIN}/for-ai`, lastModified: directiveModified },
    { url: `${SITE_ORIGIN}/faq`, lastModified: siteCopyModified },
    { url: `${SITE_ORIGIN}/math`, lastModified: new Date("2026-10-08T00:00:00.000Z") },
    { url: `${SITE_ORIGIN}/methodology`, lastModified: new Date("2026-10-02T00:00:00.000Z") },
    { url: `${SITE_ORIGIN}/author/martin-erlic`, lastModified: discoveryModified },
    { url: `${SITE_ORIGIN}${BOOK.pdf}`, lastModified: bookPdfModified },
    { url: `${SITE_ORIGIN}${PAPER.pdfPath}`, lastModified: paperModified },
    ...COMPANION_PAPERS.map((paper) => ({
      url: `${SITE_ORIGIN}${paper.pdfPath}`,
      lastModified: paper.publishedDate
        ? new Date(`${paper.publishedDate}T00:00:00.000Z`)
        : researchModified,
    })),
  ];
}
