import type { Metadata } from "next";
import Image from "next/image";
import Link from "next/link";

import { BLOG, BLOG_AUTHOR, BLOG_POSTS, formatBlogDate } from "@/lib/blog";
import { SITE_ORIGIN } from "@/lib/site";
import styles from "./blog.module.css";

export const metadata: Metadata = {
  title: BLOG.title,
  description: BLOG.description,
  alternates: { canonical: BLOG.path },
  openGraph: {
    type: "website", siteName: "Shadow Futures", url: BLOG.path,
    title: BLOG.title, description: BLOG.description,
  },
  twitter: { card: "summary_large_image", title: BLOG.title, description: BLOG.description },
};

export default function BlogPage() {
  const blog = {
    "@context": "https://schema.org",
    "@type": "Blog",
    "@id": `${SITE_ORIGIN}${BLOG.path}#blog`,
    url: `${SITE_ORIGIN}${BLOG.path}`,
    name: BLOG.title,
    description: BLOG.description,
    author: BLOG_AUTHOR,
    inLanguage: "en",
    blogPost: BLOG_POSTS.map((post) => ({
      "@type": "BlogPosting",
      "@id": `${SITE_ORIGIN}${post.path}#article`,
      url: `${SITE_ORIGIN}${post.path}`,
      headline: post.title,
      datePublished: post.published,
      author: BLOG_AUTHOR,
    })),
  };

  return (
    <main id="main-content" className={styles.page}>
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(blog).replace(/</g, "\\u003c") }} />
      <div className={styles.archive}>
        <header className={styles.masthead}>
          <h1>Shadow Futures Blog</h1>
          <p>{BLOG.description}</p>
        </header>
        {BLOG_POSTS.map((post) => (
          <article className={styles.entry} key={post.path}>
            <div>
              <time className={styles.dateline} dateTime={post.published}>{formatBlogDate(post.published)}</time>
              <h2><Link href={post.path}>{post.title}</Link></h2>
              <p>{post.description}</p>
            </div>
            <Image src={post.image} alt={post.imageAlt} width={1400} height={684} sizes="(max-width: 720px) 90vw, 40vw" />
          </article>
        ))}
        <nav className={`${styles.archiveFooter} ${styles.moreLinks}`} aria-labelledby="blog-research">
          <h2 id="blog-research">Explore the research</h2>
          <ul>
            <li><Link href="/book">Read the free Shadow Futures book</Link></li>
            <li><Link href="/playground">Try the comparison-budget simulator</Link></li>
          </ul>
        </nav>
      </div>
    </main>
  );
}
