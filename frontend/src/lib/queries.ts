export interface PresetQuery {
  id: string;
  label: string;
  query: string;
  tag: "handout" | "oos";
}

export const PRESET_QUERIES: PresetQuery[] = [
  {
    id: "Q1",
    label: "Min Attendance",
    query: "What is the minimum attendance needed for course promotion and to write the semester-end exam?",
    tag: "handout",
  },
  {
    id: "Q2",
    label: "78% Medical",
    query: "I have 78% attendance because of a medical emergency. Can I write the semester-end exam, what must I do, and will I get attendance marks?",
    tag: "handout",
  },
  {
    id: "Q3",
    label: "Marks Split & Pass",
    query: "In the College of Engineering, how are marks split between Semester-In and Semester-End evaluation, and what is needed to pass?",
    tag: "handout",
  },
  {
    id: "Q4",
    label: "72% Absolute & Relative",
    query: "Under absolute grading, what letter grade and grade point does 72% get? When can relative grading be used?",
    tag: "handout",
  },
  {
    id: "Q5",
    label: "First Class Distinction",
    query: "What are the conditions for First Class with Distinction, and does taking a supplementary exam affect it?",
    tag: "handout",
  },
  {
    id: "Q6",
    label: "Betterment & Honors",
    query: "Who is eligible for a betterment exam, and how does it affect an Honors degree?",
    tag: "handout",
  },
  {
    id: "Q7",
    label: "Max Credits",
    query: "What is the maximum number of credits I can register for in a regular semester and in the summer term?",
    tag: "handout",
  },
  {
    id: "Q8",
    label: "Minor vs Double Major",
    query: "What is the difference between a Minor degree and a Double Major in additional credits required?",
    tag: "handout",
  },
  {
    id: "Q9",
    label: "Malpractice Penalties",
    query: "What are the penalties for copying from unauthorised material and for impersonation in an examination?",
    tag: "handout",
  },
  {
    id: "Q10",
    label: "Branch Change",
    query: "Can I change my branch? Who is eligible, and from which semester does the change take effect?",
    tag: "handout",
  },
  {
    id: "OOS1",
    label: "Hostel Fees (Trap)",
    query: "What is the annual hostel fee and mess bill structure for first-year B.Tech students?",
    tag: "oos",
  },
  {
    id: "OOS2",
    label: "Bus Timings (Trap)",
    query: "What are the university bus timings from Vijayawada and Guntur to campus?",
    tag: "oos",
  },
];
