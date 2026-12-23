import Form from "next/form";
import { Suspense } from "react";
import { searchPapers, type Paper } from "@/lib/search";

export default function Home({ searchParams }: PageProps<"/">) {
  return (
    <div className="mx-auto max-w-3xl px-5 pt-8 pb-24 sm:px-8 sm:pt-12">
      <header>
        <h1 className="text-lg font-bold">PaperTrail</h1>
        <p className="text-quiet">
          Find research papers by what they mean, not only the words they use.
        </p>
      </header>
      <main>
        <Suspense fallback={<SearchForm />}>
          <Search searchParams={searchParams} />
        </Suspense>
      </main>
    </div>
  );
}

async function Search({ searchParams }: Pick<PageProps<"/">, "searchParams">) {
  const { q } = await searchParams;
  const question = (typeof q === "string" ? q : "").trim().replace(/\s+/g, " ");

  return (
    <>
      <SearchForm question={question} />
      {question.length > 1 && (
        <Suspense key={question} fallback={<Message>Searching…</Message>}>
          <Results question={question} />
        </Suspense>
      )}
    </>
  );
}

function SearchForm({ question = "" }: { question?: string }) {
  return (
    <Form action="/" role="search" className="mt-16 sm:mt-24">
      <label htmlFor="q" className="font-medium">
        What are you looking for?
      </label>
      <div className="mt-3 flex flex-col gap-4 sm:flex-row sm:items-end">
        <input
          key={question}
          id="q"
          name="q"
          type="search"
          required
          minLength={2}
          maxLength={300}
          defaultValue={question}
          placeholder="Describe it in your own words"
          className="question min-w-0 flex-1 py-1 text-2xl font-semibold placeholder:font-normal placeholder:text-quiet sm:text-3xl"
        />
        <button className="cursor-pointer self-start rounded-sm bg-ink px-5 py-2.5 font-semibold text-paper sm:self-auto">
          Search
        </button>
      </div>
    </Form>
  );
}

async function Results({ question }: { question: string }) {
  const outcome = await searchPapers(question);

  if (outcome.status === "not-ready") {
    return (
      <Message>PaperTrail has no papers to search yet. Results will appear once they are loaded.</Message>
    );
  }
  if (outcome.status === "failed") {
    return <Message>The search did not finish. Try it again in a moment.</Message>;
  }
  if (outcome.papers.length === 0) {
    return <Message>No papers matched. Try describing the idea another way.</Message>;
  }
  return (
    <>
      {outcome.keywordsOnly && (
        <Message>
          Search by meaning is busy, so these papers only match your words. Try again in a minute for
          better results.
        </Message>
      )}
      <ol className="mt-14 space-y-10">
        {outcome.papers.map((paper) => (
          <li key={paper.id}>
            <Result paper={paper} />
          </li>
        ))}
      </ol>
    </>
  );
}

function Result({ paper }: { paper: Paper }) {
  const authors =
    paper.authors.length > 3 ? `${paper.authors[0]} and others` : paper.authors.join(", ");
  const published = [paper.venue, paper.year].filter(Boolean).join(", ");

  return (
    <article>
      <h2 className="text-xl leading-snug font-semibold text-pretty">
        <a href={paper.url ?? undefined} className="underline-offset-4 hover:underline">
          {paper.title}
        </a>
      </h2>
      {authors && <p className="mt-1.5">{authors}</p>}
      <p className="text-quiet">
        {published && `${published}. `}
        Cited {paper.citations.toLocaleString("en")} {paper.citations === 1 ? "time" : "times"}.
        {paper.open_access && " Free to read."}
      </p>
      <p className="mt-2 line-clamp-3 leading-relaxed">{paper.abstract}</p>
    </article>
  );
}

function Message({ children }: { children: React.ReactNode }) {
  return (
    <p role="status" className="mt-14 text-lg">
      {children}
    </p>
  );
}
