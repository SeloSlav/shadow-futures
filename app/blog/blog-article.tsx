import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";

import { BLOG, BLOG_AUTHOR, BLOG_POSTS, formatBlogDate, type BlogPost } from "@/lib/blog";
import { AUTHOR } from "@/lib/paper/citation";
import { SITE_ORIGIN } from "@/lib/site";
import styles from "./blog.module.css";

type References = Record<string, { cite: string; entry: ReactNode; url: string }>;

export function articleMetadata(post: BlogPost): Metadata {
  const image = { url: post.image, width: 1400, height: 684, alt: post.imageAlt };
  return {
    title: post.title,
    description: post.description,
    authors: [{ name: AUTHOR.name, url: AUTHOR.path }],
    alternates: { canonical: post.path },
    openGraph: {
      type: "article", siteName: "Shadow Futures", title: post.title, description: post.description,
      url: post.path, publishedTime: post.published, section: post.section,
      authors: [BLOG_AUTHOR.url], images: [image],
    },
    twitter: { card: "summary_large_image", title: post.title, description: post.description, images: [image] },
  };
}

export function BlogArticle({ post, references, children }: { post: BlogPost; references: References; children: ReactNode }) {
  const url = `${SITE_ORIGIN}${post.path}`;
  const morePosts = BLOG_POSTS.filter((other) => other.path !== post.path).slice(0, 3);
  const article = {
    "@context": "https://schema.org",
    "@type": "BlogPosting",
    "@id": `${url}#article`,
    url,
    mainEntityOfPage: url,
    isPartOf: { "@id": `${SITE_ORIGIN}${BLOG.path}#blog` },
    headline: post.title,
    description: post.description,
    image: `${SITE_ORIGIN}${post.image}`,
    datePublished: post.published,
    articleSection: post.section,
    author: BLOG_AUTHOR,
    publisher: { "@type": "Organization", name: "Shadow Futures", url: SITE_ORIGIN },
    inLanguage: "en",
    citation: Object.values(references).map(({ url }) => url),
  };
  return (
    <main id="main-content" className={styles.page}>
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(article).replace(/</g, "\\u003c") }} />
      <article className={styles.article}>
        <header>
          <Link className={styles.back} href={BLOG.path}>← Shadow Futures Blog</Link>
          <h1>{post.title}</h1>
          <p className={styles.standfirst}>{post.standfirst}</p>
          <p className={styles.byline}>
            <span>By <Link href={AUTHOR.path} rel="author">{AUTHOR.name}</Link></span>
            <span aria-hidden="true">·</span>
            <time dateTime={post.published}>{formatBlogDate(post.published)}</time>
          </p>
        </header>
        <div className={styles.prose}>
          {children}
          <h2 id="references">References</h2>
          <ul className={styles.references}>
            {Object.entries(references).map(([id, ref]) => (
              <li key={id} id={`ref-${id}`}>{ref.entry} <a href={ref.url}>{ref.url}</a></li>
            ))}
          </ul>
        </div>
        <footer>
          {morePosts.length > 0 && (
            <nav className={styles.moreLinks} aria-labelledby="more-posts">
              <h2 id="more-posts">More posts</h2>
              <ul>
                {morePosts.map((other) => (
                  <li key={other.path}><Link href={other.path}>{other.title}</Link></li>
                ))}
              </ul>
            </nav>
          )}
          <Link href={BLOG.path}>← All blog posts</Link>
        </footer>
      </article>
    </main>
  );
}
